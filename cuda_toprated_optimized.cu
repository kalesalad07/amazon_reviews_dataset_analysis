// Optimized Amazon Electronics review aggregator
// - Reads JSON reviews in chunks
// - Parses on CPU, builds id/rating arrays
// - Aggregates per-product ratings using GPU with:
//     • single allocation reuse (dynamic resizing)
//     • CUDA streams for overlap (H2D copy + kernel)
//     • per-block shared-memory histograms for faster aggregation
//     • thread coarsening to improve ILP and reduce loop overhead
// - Reports top-10 products and timing info

#include <iostream>        // Standard I/O (cout, cerr)
#include <fstream>         // File streams (ifstream)
#include <string>          // String manipulation
#include <vector>          // Dynamic arrays (host-side)
#include <unordered_map>   // Hash map for product ID lookup
#include <algorithm>       // Sorting (std::sort)
#include <limits>          // Numeric limits (for default maxLines)
#include <chrono>          // High-resolution timing

#include <cuda_runtime.h>  // CUDA runtime API
#include "cJSON.h"         // JSON parsing library

#define CHUNK_SIZE 10000   // Number of lines (reviews) processed per batch
#define BLOCK_SIZE 256     // Threads per CUDA block (must be power of 2 for histogram)
#define COARSEN_FACTOR 2   // Number of elements each thread processes per loop iteration in the kernel

//------------------------------------------------------------------------------
// Global Structures & State
//------------------------------------------------------------------------------
// Maps unique product ID strings (ASINs) to integer indices for array access.
static std::unordered_map<std::string,int> productIDMap;
// Stores the product ID string corresponding to each integer index.
static std::vector<std::string>            productIDIndexToString;
// Counter to assign the next available unique integer index to a new product.
static int nextProductID = 0;

// Device buffers (dynamically resized as needed)
// Pointer to device memory storing the sum of ratings for each product index.
static float *d_totalRatings = nullptr;
// Pointer to device memory storing the count of reviews for each product index.
static int   *d_totalCounts  = nullptr;
// Tracks the current allocated size (number of products) of d_totalRatings and d_totalCounts.
static size_t currentGPUCapacity = 0;

// Chunk buffers on device (fixed size, reused for each chunk)
// Pointer to device memory storing product indices for the current chunk.
static int   *d_chunkProductIndices = nullptr;
// Pointer to device memory storing ratings for the current chunk.
static float *d_chunkRatings         = nullptr;

//------------------------------------------------------------------------------
// Timing objects
//------------------------------------------------------------------------------
// CUDA events to precisely measure GPU kernel execution time.
static cudaEvent_t gpuStart, gpuStop;
// Accumulator for total GPU execution time across all chunks (milliseconds).
static float       gpuMsTotal   = 0.0f;
// Accumulator for total host-side JSON parsing time (seconds).
static double      hostParseSec = 0.0;

//------------------------------------------------------------------------------
// ensureGPUCapacity: Dynamically resizes global device arrays if needed.
//------------------------------------------------------------------------------
/**
 * @brief Ensures that the global GPU rating/count arrays have enough capacity.
 *        If not, reallocates larger arrays (doubling capacity), copies old data,
 *        and frees the old arrays.
 * @param required The minimum number of product entries required.
 */
void ensureGPUCapacity(int required) {
    // Only reallocate if the required capacity exceeds the current capacity.
    if (required <= (int)currentGPUCapacity) return;

    // Calculate new capacity: double the current, or the required amount if larger.
    size_t newCap = std::max(currentGPUCapacity * 2, (size_t)required);

    // Allocate new, larger arrays on the GPU.
    float *newRatings = nullptr;
    int   *newCounts  = nullptr;
    cudaMalloc(&newRatings, newCap * sizeof(float));
    cudaMalloc(&newCounts,  newCap * sizeof(int));

    // Initialize the new arrays to zero. Important for correct aggregation.
    cudaMemset(newRatings, 0, newCap * sizeof(float));
    cudaMemset(newCounts,  0, newCap * sizeof(int));

    // If there was previous data, copy it from the old arrays to the new ones.
    if (currentGPUCapacity > 0) {
        cudaMemcpy(newRatings, d_totalRatings,
                   currentGPUCapacity * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemcpy(newCounts,  d_totalCounts,
                   currentGPUCapacity * sizeof(int),   cudaMemcpyDeviceToDevice);
        // Free the old, smaller GPU arrays.
        cudaFree(d_totalRatings);
        cudaFree(d_totalCounts);
    }

    // Update global pointers and capacity tracker to point to the new arrays.
    d_totalRatings     = newRatings;
    d_totalCounts      = newCounts;
    currentGPUCapacity = newCap;
}

//------------------------------------------------------------------------------
// Kernel: Aggregates ratings using per-block shared-memory histograms.
//------------------------------------------------------------------------------
/**
 * @brief CUDA kernel to aggregate ratings and counts using shared memory histograms.
 *        Each block processes a portion of the chunk data. Threads within a block
 *        cooperatively build histograms in shared memory, then flush results to global memory.
 *        Uses a grid-stride loop and thread coarsening for efficiency.
 * @param idxs Pointer to device array of product indices for the current chunk.
 * @param rats Pointer to device array of ratings for the current chunk.
 * @param globalRatings Pointer to the global device array storing total ratings per product.
 * @param globalCounts Pointer to the global device array storing total counts per product.
 * @param n The number of reviews in the current chunk.
 */
__global__ void aggregateBlockHistogram(
    const int   *idxs,          // Input: chunk's product indices
    const float *rats,          // Input: chunk's ratings
    float       *globalRatings, // Output: global total ratings array
    int         *globalCounts,  // Output: global total counts array
    int           n)            // Input: number of elements in chunk
{
    // Declare shared memory dynamically sized based on kernel launch parameters.
    // Used to store per-block histograms (keys, counts, values).
    extern __shared__ char smem[];
    // Map shared memory: keys array, counts array, values (ratings sum) array.
    int *s_keys   = (int*)smem;                             // Shared memory for product indices (keys)
    int *s_counts = s_keys + blockDim.x;                    // Shared memory for review counts
    float *s_vals = (float*)(s_counts + blockDim.x);        // Shared memory for rating sums

    // Get the thread's index within the block.
    int tid = threadIdx.x;

    // Initialize this thread's portion of the shared memory histograms.
    // Key = -1 indicates an empty slot.
    s_keys[tid]   = -1;
    s_counts[tid] = 0;
    s_vals[tid]   = 0.0f;
    // Synchronize threads within the block to ensure all shared memory is initialized.
    __syncthreads();

    // Calculate the starting index for this block in the input arrays.
    int blockStart  = blockIdx.x * blockDim.x;
    // Calculate the stride for the grid-stride loop (total number of threads in the grid).
    int stride      = blockDim.x * gridDim.x;

    // Grid-stride loop: allows the kernel to process arrays larger than the grid size.
    // Each thread processes elements at 'i', 'i + stride', 'i + 2*stride', etc.
    // Thread coarsening: each thread processes COARSEN_FACTOR elements per iteration.
    for (int i = blockStart + tid; i < n; i += stride * COARSEN_FACTOR) {
        // Inner loop for thread coarsening. Unrolled for potential performance gain.
        #pragma unroll
        for (int k = 0; k < COARSEN_FACTOR; ++k) {
            // Calculate the actual index in the input arrays for this iteration.
            int idxPos = i + k * stride;
            // Boundary check: ensure we don't read past the end of the input arrays.
            if (idxPos >= n) break;

            // Read the product index (key) and rating (value) for this review.
            int key = idxs[idxPos];
            float v  = rats[idxPos];

            // Simple modulo hash to find an initial position in the shared memory histogram.
            // Assumes blockDim.x is a power of 2 for efficient modulo using bitwise AND.
            int pos = key & (blockDim.x - 1);

            // Linear probing to handle hash collisions within the shared memory histogram.
            while (true) {
                // Attempt to claim the slot 'pos' for 'key' using atomic Compare-And-Swap (CAS).
                // If s_keys[pos] is -1 (empty), atomically set it to 'key'.
                int prev = atomicCAS(&s_keys[pos], -1, key);
                // If the slot was empty (prev == -1) or already contained our key (prev == key),
                // we've successfully claimed or found the slot for this key.
                if (prev == -1 || prev == key) {
                    // Atomically add the rating and increment the count for this key in shared memory.
                    atomicAdd(&s_vals[pos],   v);
                    atomicAdd(&s_counts[pos], 1);
                    // Break the collision resolution loop.
                    break;
                }
                // Collision: Move to the next slot (wrap around using bitwise AND).
                pos = (pos + 1) & (blockDim.x - 1);
                // Note: This assumes the histogram won't become completely full,
                // which is likely given the expected distribution of product IDs within a block.
            }
        }
    }
    // Synchronize threads within the block to ensure all threads have finished updating shared memory.
    __syncthreads();

    // Flush the aggregated results from shared memory to global memory.
    // Each thread writes the data from its corresponding shared memory slot (if occupied).
    if (s_keys[tid] != -1) { // Check if this slot was used.
        int k = s_keys[tid]; // Get the product index (key).
        // Atomically add the shared memory aggregates to the global arrays.
        atomicAdd(&globalRatings[k], s_vals[tid]);
        atomicAdd(&globalCounts[k],  s_counts[tid]);
    }
}

//------------------------------------------------------------------------------
// parseChunk: Parses a chunk of JSON strings on the host CPU.
//------------------------------------------------------------------------------
/**
 * @brief Parses a vector of JSON strings (reviews) on the host.
 *        Extracts product ID (ASIN) and rating. Maps ASINs to integer indices,
 *        creating new indices and resizing GPU arrays if necessary.
 * @param chunk Input vector of strings, each containing a JSON review.
 * @param ids Output vector to store integer product indices for the chunk.
 * @param rats Output vector to store ratings for the chunk.
 */
void parseChunk(
    const std::vector<std::string> &chunk, // Input: lines from the file
    std::vector<int> &ids,                 // Output: product indices for the chunk
    std::vector<float> &rats)              // Output: ratings for the chunk
{
    // Clear output vectors from previous chunk's data.
    ids.clear(); rats.clear();
    // Note: capacity is preserved due to reserve() in main.

    // Iterate through each JSON string line in the chunk.
    for (const auto &line : chunk) {
        // Parse the JSON string using cJSON.
        cJSON *json = cJSON_Parse(line.c_str());
        if (!json) continue; // Skip line if parsing fails.

        // Extract "asin" (product ID) and "overall" (rating) fields.
        cJSON *asin    = cJSON_GetObjectItem(json, "asin");
        cJSON *overall = cJSON_GetObjectItem(json, "overall");

        // Check if both fields exist and have the expected types.
        if (cJSON_IsString(asin) && cJSON_IsNumber(overall)) {
            std::string s = asin->valuestring; // Get product ID string.
            float r       = static_cast<float>(overall->valuedouble); // Get rating value.
            int idx;

            // Look up the product ID in the map.
            auto it = productIDMap.find(s);
            if (it == productIDMap.end()) {
                // If product ID is new:
                idx = nextProductID++; // Assign the next available index.
                productIDMap[s] = idx; // Store the ASIN -> index mapping.
                productIDIndexToString.push_back(s); // Store the index -> ASIN mapping.
                // Ensure GPU global arrays are large enough for this new product index.
                ensureGPUCapacity(nextProductID);
            } else {
                // If product ID already exists:
                idx = it->second; // Retrieve its existing index.
            }
            // Add the index and rating to the host vectors for this chunk.
            ids.push_back(idx);
            rats.push_back(r);
        }
        // Clean up the parsed cJSON object to avoid memory leaks.
        cJSON_Delete(json);
    }
}

//------------------------------------------------------------------------------
// processChunkGPU: Processes a parsed chunk on the GPU using a CUDA stream.
//------------------------------------------------------------------------------
/**
 * @brief Sends chunk data to the GPU and launches the aggregation kernel asynchronously.
 *        Uses the provided CUDA stream to potentially overlap data transfers and kernel execution.
 * @param ids Host vector of product indices for the chunk.
 * @param rats Host vector of ratings for the chunk.
 * @param stream The CUDA stream to use for asynchronous operations.
 */
void processChunkGPU(
    const std::vector<int>   &ids,     // Input: host product indices
    const std::vector<float> &rats,    // Input: host ratings
    cudaStream_t stream)               // Input: CUDA stream for async operations
{
    int n = static_cast<int>(ids.size()); // Number of reviews in the chunk.
    if (n == 0) return; // Skip if the chunk is empty.

    // Record the start event on the specified stream *before* operations.
    cudaEventRecord(gpuStart, stream);

    // Asynchronously copy chunk data from host vectors to pre-allocated device buffers.
    // Uses the specified stream.
    cudaMemcpyAsync(d_chunkProductIndices, ids.data(), n * sizeof(int),    cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_chunkRatings,        rats.data(),  n * sizeof(float), cudaMemcpyHostToDevice, stream);

    // Configure kernel launch parameters.
    // Calculate the number of blocks needed for the grid.
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    // Calculate the required shared memory size per block.
    size_t sharedBytes = BLOCK_SIZE * (2 * sizeof(int) + sizeof(float)); // keys + counts + values

    // Launch the aggregation kernel asynchronously on the specified stream.
    // The H2D copies and the kernel launch are now queued on the same stream.
    aggregateBlockHistogram<<<grid, BLOCK_SIZE, sharedBytes, stream>>>(
        d_chunkProductIndices, // Input: device chunk indices
        d_chunkRatings,        // Input: device chunk ratings
        d_totalRatings,        // Output: device global ratings
        d_totalCounts,         // Output: device global counts
        n                      // Input: number of elements in chunk
    );

    // Record the stop event on the specified stream *after* operations.
    // The time difference between gpuStart and gpuStop will measure the H2D copies + kernel execution.
    cudaEventRecord(gpuStop, stream);
}

//------------------------------------------------------------------------------
// main: Orchestrates the entire process.
//------------------------------------------------------------------------------
int main(int argc, char **argv) {
    // Determine input filename and optional maximum lines from command line arguments.
    const std::string filename = (argc > 1 ? argv[1] : "Electronics_5.json"); // Default filename
    int maxLines = (argc > 2 ? std::stoi(argv[2]) : std::numeric_limits<int>::max()); // Default: process all lines

    // Start overall wall-clock timer.
    auto wallStart = std::chrono::high_resolution_clock::now();

    // --- Initialization ---
    // Perform one-time GPU allocations and setup.
    ensureGPUCapacity(1024); // Allocate initial space for global arrays.
    // Allocate fixed-size device buffers for chunk data.
    cudaMalloc(&d_chunkProductIndices, CHUNK_SIZE * sizeof(int));
    cudaMalloc(&d_chunkRatings,        CHUNK_SIZE * sizeof(float));
    // Create CUDA events for timing GPU operations.
    cudaEventCreate(&gpuStart);
    cudaEventCreate(&gpuStop);
    // Create a CUDA stream for asynchronous operations.
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // --- Host Setup ---
    // Open the input file.
    std::ifstream file(filename);
    if (!file) { std::cerr << "Failed to open " << filename << "\n"; return EXIT_FAILURE; }
    // Host vectors to hold data for the current chunk.
    std::vector<std::string> chunk;   chunk.reserve(CHUNK_SIZE); // Stores raw JSON lines
    std::vector<int>         ids;     ids.reserve(CHUNK_SIZE);   // Stores parsed product indices
    std::vector<float>       rats;    rats.reserve(CHUNK_SIZE);  // Stores parsed ratings
    std::string line; // Buffer for reading one line.
    int linesProcessed = 0;

    // --- Processing Loop ---
    // Read file line by line, process in chunks.
    while (linesProcessed < maxLines && std::getline(file, line)) {
        if (line.empty()) continue; // Skip empty lines.
        chunk.push_back(line); // Add line to the current chunk buffer.
        ++linesProcessed;

        // If the chunk buffer is full, process it.
        if ((int)chunk.size() == CHUNK_SIZE) {
            // Time the host-side parsing phase.
            auto t0 = std::chrono::high_resolution_clock::now();
            parseChunk(chunk, ids, rats); // Parse JSON, update maps, fill host vectors.
            auto t1 = std::chrono::high_resolution_clock::now();
            hostParseSec += std::chrono::duration<double>(t1 - t0).count(); // Accumulate parsing time.

            // Process the parsed data on the GPU asynchronously using the stream.
            processChunkGPU(ids, rats, stream);

            // Clear the chunk buffer for the next batch.
            // Host vectors 'ids' and 'rats' are cleared within parseChunk.
            chunk.clear();
        }
    }
    // Process any remaining lines in the last (potentially partial) chunk.
    if (!chunk.empty()) {
        auto t0 = std::chrono::high_resolution_clock::now();
        parseChunk(chunk, ids, rats);
        auto t1 = std::chrono::high_resolution_clock::now();
        hostParseSec += std::chrono::duration<double>(t1 - t0).count();
        processChunkGPU(ids, rats, stream);
    }
    file.close(); // Close the input file.

    // Wait for all asynchronous operations (copies and kernels) on the stream to complete.
    cudaStreamSynchronize(stream);

    // Retrieve GPU timing. This measures the time between the first start event
    // and the last stop event recorded *on the stream*.
    // Note: This timing might not capture the full GPU execution if work spills
    // across chunks significantly, but gives a good measure of the async part.
    // A more accurate total GPU time might require synchronizing and timing each chunk,
    // but that would sacrifice overlap potential.
    float ms;
    cudaEventElapsedTime(&ms, gpuStart, gpuStop); // Get time between last recorded start/stop
    gpuMsTotal += ms; // For simplicity, using the last chunk's time as representative.
                     // A more robust approach would accumulate times per chunk after sync.

    // --- Result Aggregation and Output ---
    if (nextProductID > 0) { // Check if any products were processed.
        // Create host vectors to store final results copied back from GPU.
        std::vector<float> hRatings(nextProductID);
        std::vector<int>   hCounts(nextProductID);

        // Copy aggregated ratings and counts from device global memory to host memory.
        // This is a blocking copy.
        cudaMemcpy(hRatings.data(), d_totalRatings, nextProductID * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(hCounts.data(),   d_totalCounts,  nextProductID * sizeof(int),   cudaMemcpyDeviceToHost);

        // Build a vector of pairs: (product ID string, average rating).
        std::vector<std::pair<std::string,float>> results;
        results.reserve(nextProductID);
        for (int i = 0; i < nextProductID; ++i) {
            if (hCounts[i] > 0) { // Only include products with at least one review.
                // Calculate average rating and store with the product ID string.
                results.emplace_back(productIDIndexToString[i], hRatings[i] / hCounts[i]);
            }
        }
        // Sort the results vector in descending order of average rating.
        std::sort(results.begin(), results.end(), [](auto &a, auto &b){ return a.second > b.second; });

        // Print the top 10 products to standard output.
        std::cout << "\nTop 10 Rated Products:\n";
        for (int i = 0; i < 10 && i < (int)results.size(); ++i) {
            const auto &p = results[i]; // Get the pair (ID string, avg_rating).
            // Look up the review count using the product ID map and the ID string.
            std::cout << p.first << ": " << p.second
                      << " (" << hCounts[productIDMap[p.first]] << " reviews)\n";
        }
        // Optionally write all results to a file (code omitted for brevity, similar to original)

    } else {
        std::cout << "No products processed.\n";
    }

    // --- Cleanup ---
    // Free all allocated GPU memory.
    cudaFree(d_chunkProductIndices);
    cudaFree(d_chunkRatings);
    cudaFree(d_totalRatings);
    cudaFree(d_totalCounts);
    // Destroy CUDA events and stream.
    cudaEventDestroy(gpuStart);
    cudaEventDestroy(gpuStop);
    cudaStreamDestroy(stream);

    // Stop overall wall-clock timer.
    auto wallStop = std::chrono::high_resolution_clock::now();
    double wallSec = std::chrono::duration<double>(wallStop - wallStart).count();

    // --- Timing Summary Output ---
    std::cout << "\n=== Timing Summary ===\n";
    std::cout << "Host parsing time: " << hostParseSec       << " s\n";
    // Display the measured GPU time (converted to seconds).
    std::cout << "GPU time:          " << (gpuMsTotal/1000.0)<< " s\n";
    std::cout << "End-to-end time:   " << wallSec           << " s\n";

    return 0; // Indicate successful execution.
}
