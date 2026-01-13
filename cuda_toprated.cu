// This program reads Amazon review data in chunks, aggregates ratings per product on the GPU,
// prints timing information (host parsing, GPU work, end-to-end),
// and finally outputs the top 10 products by average rating.

#include <iostream> // For standard input/output operations (like cout, cerr)
#include <fstream>  // For file stream operations (like ifstream, ofstream)
#include <string>   // For using the string class
#include <unordered_map> // For mapping product IDs (strings) to integer indices
#include <vector>   // For dynamic arrays (used for host-side data storage)
#include <algorithm>// For sorting algorithms (std::sort)
#include <cuda_runtime.h> // Core CUDA runtime library functions (memory management, kernel launch)
#include "cJSON.h"  // For parsing JSON data from the input file
#include <limits>   // For numeric limits (used for default maxLines)
#include <chrono>   // For high-resolution timing (wall-clock & host parsing)

#define CHUNK_SIZE 10000  // Defines the number of review lines processed in each batch

// --- Global Data Structures ---
// Maps unique product ID strings (ASINs) to integer indices for array access.
std::unordered_map<std::string, int> productIDMap;
// Stores the product ID string corresponding to each integer index.
std::vector<std::string> productIDIndexToString;
// Counter to assign the next available unique integer index to a new product.
int nextProductID = 0;

// --- GPU Data Pointers ---
// Pointer to device memory storing the sum of ratings for each product index.
float *d_totalRatings = nullptr;
// Pointer to device memory storing the count of reviews for each product index.
int   *d_totalCounts  = nullptr;
// Tracks the current allocated size (number of products) of d_totalRatings and d_totalCounts.
size_t currentGPUCapacity = 0;

// Pointers to device memory for storing the product indices and ratings of the current chunk being processed.
int   *d_chunkProductIndices = nullptr;
float *d_chunkRatings         = nullptr;

// --- Timing Variables ---
// CUDA events to precisely measure GPU kernel execution time.
cudaEvent_t gpuStart, gpuStop;
// Accumulator for total GPU execution time in milliseconds.
float       gpuMsTotal    = 0.0f;
// Accumulator for total host-side JSON parsing time in seconds.
double      hostParseSec  = 0.0;

/**
 * @brief Ensures that the GPU global rating/count arrays have enough capacity.
 *        If not, reallocates larger arrays, copies old data, and frees old arrays.
 * @param requiredCapacity The minimum number of product entries required.
 */
void ensureGPUCapacity(int requiredCapacity) {
    // Check if reallocation is needed
    if (requiredCapacity > currentGPUCapacity) {
        // Determine new capacity (double the current, or the required amount if larger)
        size_t newCapacity = std::max(currentGPUCapacity * 2, (size_t)requiredCapacity);
        float *d_newRatings = nullptr;
        int   *d_newCounts  = nullptr;

        // Allocate new, larger arrays on the GPU
        cudaMalloc(&d_newRatings, newCapacity * sizeof(float));
        cudaMalloc(&d_newCounts,  newCapacity * sizeof(int));
        // Initialize new arrays to zero
        cudaMemset(d_newRatings, 0, newCapacity * sizeof(float));
        cudaMemset(d_newCounts,  0, newCapacity * sizeof(int));

        // If there was previous data, copy it to the new arrays
        if (currentGPUCapacity > 0) {
            cudaMemcpy(d_newRatings, d_totalRatings, currentGPUCapacity * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_newCounts,  d_totalCounts,  currentGPUCapacity * sizeof(int),   cudaMemcpyDeviceToDevice);
            // Free the old, smaller GPU arrays
            cudaFree(d_totalRatings);
            cudaFree(d_totalCounts);
        }

        // Update global pointers and capacity tracker
        d_totalRatings     = d_newRatings;
        d_totalCounts      = d_newCounts;
        currentGPUCapacity = newCapacity;
    }
}

/**
 * @brief CUDA kernel to atomically aggregate ratings and counts for products.
 *        Each thread processes one review from the current chunk.
 * @param idxs Pointer to device array of product indices for the current chunk.
 * @param rats Pointer to device array of ratings for the current chunk.
 * @param globalRatings Pointer to the global device array storing total ratings per product.
 * @param globalCounts Pointer to the global device array storing total counts per product.
 * @param n The number of reviews in the current chunk.
 */
__global__ void aggregateRatingsKernel(int *idxs, float *rats,
                                       float *globalRatings, int *globalCounts,
                                       int n) {
    // Calculate the global thread ID
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure the thread ID is within the bounds of the chunk data
    if (tid < n) {
        int p = idxs[tid];   // Get the product index for this review
        float r = rats[tid]; // Get the rating for this review

        // Atomically add the rating and increment the count for the corresponding product index
        // atomicAdd ensures that concurrent updates from different threads are handled correctly.
        atomicAdd(&globalRatings[p], r);
        atomicAdd(&globalCounts[p],    1);
    }
}

/**
 * @brief Parses a chunk of JSON strings (reviews) on the host.
 *        Extracts product ID (ASIN) and rating. Maps ASINs to integer indices,
 *        creating new indices if necessary and ensuring GPU capacity.
 * @param chunk Vector of strings, each containing a JSON review.
 * @param chunkProductIndices Output vector to store integer product indices for the chunk.
 * @param chunkRatings Output vector to store ratings for the chunk.
 */
void parseChunk(const std::vector<std::string> &chunk,
                std::vector<int> &chunkProductIndices,
                std::vector<float> &chunkRatings) {
    // Prepare output vectors for the current chunk's data
    chunkProductIndices.clear();
    chunkRatings.clear();
    chunkProductIndices.reserve(chunk.size()); // Reserve space to avoid reallocations
    chunkRatings.reserve(chunk.size());

    // Iterate through each JSON string in the chunk
    for (const auto &line : chunk) {
        // Parse the JSON string
        cJSON *json = cJSON_Parse(line.c_str());
        if (!json) continue; // Skip if parsing fails

        // Extract "asin" (product ID) and "overall" (rating) fields
        cJSON *asin    = cJSON_GetObjectItem(json, "asin");
        cJSON *overall = cJSON_GetObjectItem(json, "overall");

        // Check if both fields exist and have the correct types
        if (cJSON_IsString(asin) && cJSON_IsNumber(overall)) {
            std::string id = asin->valuestring; // Get product ID string
            float rating   = static_cast<float>(overall->valuedouble); // Get rating value
            int idx;

            // Find the integer index for this product ID
            auto it = productIDMap.find(id);
            if (it == productIDMap.end()) {
                // If product ID is new:
                idx = nextProductID++; // Assign the next available index
                productIDMap[id] = idx; // Store the mapping
                productIDIndexToString.push_back(id); // Store the reverse mapping
                // Ensure GPU arrays are large enough for the new product index
                ensureGPUCapacity(nextProductID);
            } else {
                // If product ID already exists:
                idx = it->second; // Retrieve its existing index
            }
            // Add the index and rating to the chunk's host vectors
            chunkProductIndices.push_back(idx);
            chunkRatings.push_back(rating);
        }
        // Clean up the parsed cJSON object
        cJSON_Delete(json);
    }
}

/**
 * @brief Processes a parsed chunk of reviews on the GPU.
 *        Copies chunk data (indices, ratings) to the device, launches the
 *        aggregation kernel, and measures kernel execution time.
 * @param chunkProductIndices Host vector of product indices for the chunk.
 * @param chunkRatings Host vector of ratings for the chunk.
 */
void processChunkOnGPU(const std::vector<int> &chunkProductIndices,
                       const std::vector<float> &chunkRatings) {
    int n = static_cast<int>(chunkProductIndices.size()); // Number of reviews in the chunk
    if (n == 0) return; // Skip if the chunk is empty

    // Start GPU timer
    cudaEventRecord(gpuStart, 0);

    // Copy chunk data from host vectors to pre-allocated device buffers
    cudaMemcpy(d_chunkProductIndices, chunkProductIndices.data(), n * sizeof(int),   cudaMemcpyHostToDevice);
    cudaMemcpy(d_chunkRatings,        chunkRatings.data(),        n * sizeof(float), cudaMemcpyHostToDevice);

    // Configure kernel launch parameters
    int blockSize = 1024; // Number of threads per block (adjust based on GPU capability)
    int numBlocks = (n + blockSize - 1) / blockSize; // Calculate number of blocks needed

    // Launch the aggregation kernel on the GPU
    aggregateRatingsKernel<<<numBlocks, blockSize>>>(
        d_chunkProductIndices, d_chunkRatings,
        d_totalRatings,        d_totalCounts,
        n);

    // Stop GPU timer and synchronize to ensure kernel completion
    cudaEventRecord(gpuStop, 0);
    cudaEventSynchronize(gpuStop); // Wait for the kernel and copies to finish

    // Calculate elapsed time for this chunk's GPU work
    float ms;
    cudaEventElapsedTime(&ms, gpuStart, gpuStop);
    gpuMsTotal += ms; // Add to the total GPU time accumulator
}

/**
 * @brief Main function: orchestrates file reading, parsing, GPU processing,
 *        result aggregation, sorting, and output.
 */
int main(int argc, char *argv[]) {
    // --- Initialization ---
    // Determine input filename and optional maximum lines to process from command line arguments
    std::string filename = (argc > 1 ? argv[1] : "Electronics_5.json"); // Default filename
    int maxLines = (argc > 2 ? std::stoi(argv[2]) : std::numeric_limits<int>::max()); // Default: process all lines

    // Start overall wall-clock timer
    auto wallStart = std::chrono::high_resolution_clock::now();

    // Initialize GPU resources: ensure initial capacity for global arrays, allocate chunk buffers
    ensureGPUCapacity(1024); // Start with a reasonable initial capacity
    cudaMalloc(&d_chunkProductIndices, CHUNK_SIZE * sizeof(int));
    cudaMalloc(&d_chunkRatings,         CHUNK_SIZE * sizeof(float));

    // Create CUDA events for timing GPU operations
    cudaEventCreate(&gpuStart);
    cudaEventCreate(&gpuStop);

    // --- File Processing Loop ---
    std::ifstream file(filename); // Open the input file
    if (!file) { std::cerr<<"Failed to open "<<filename<<"\n"; return EXIT_FAILURE; }

    std::string line; // Buffer for reading one line
    std::vector<std::string> chunk; // Host buffer to hold lines for the current chunk
    std::vector<int>         chunkProductIndices; // Host buffer for parsed indices
    std::vector<float>       chunkRatings;        // Host buffer for parsed ratings
    chunk.reserve(CHUNK_SIZE); // Pre-allocate space for efficiency
    int linesProcessed = 0;

    // Read file line by line until EOF or maxLines is reached
    while (linesProcessed < maxLines && std::getline(file, line)) {
        if (line.empty()) continue; // Skip empty lines
        chunk.push_back(line); // Add line to the current chunk
        ++linesProcessed;

        // If the chunk is full, process it
        if (static_cast<int>(chunk.size()) >= CHUNK_SIZE) {
            // Time the host-side parsing
            auto t0 = std::chrono::high_resolution_clock::now();
            parseChunk(chunk, chunkProductIndices, chunkRatings);
            auto t1 = std::chrono::high_resolution_clock::now();
            hostParseSec += std::chrono::duration<double>(t1 - t0).count(); // Accumulate parsing time

            // Process the parsed data on the GPU
            processChunkOnGPU(chunkProductIndices, chunkRatings);

            // Clear the chunk buffer for the next batch
            chunk.clear();
        }
    }

    // Process any remaining lines in the last (potentially partial) chunk
    if (!chunk.empty()) {
        auto t0 = std::chrono::high_resolution_clock::now();
        parseChunk(chunk, chunkProductIndices, chunkRatings);
        auto t1 = std::chrono::high_resolution_clock::now();
        hostParseSec += std::chrono::duration<double>(t1 - t0).count();
        processChunkOnGPU(chunkProductIndices, chunkRatings);
    }
    file.close(); // Close the input file

    // --- Result Aggregation and Output ---
    if (nextProductID > 0) { // Check if any products were processed
        // Create host vectors to store final results copied back from GPU
        std::vector<float> h_totalRatings(nextProductID);
        std::vector<int>   h_totalCounts(nextProductID);

        // Copy aggregated ratings and counts from device memory to host memory
        cudaMemcpy(h_totalRatings.data(), d_totalRatings, nextProductID * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_totalCounts.data(),  d_totalCounts,  nextProductID * sizeof(int),   cudaMemcpyDeviceToHost);

        // Build a vector of pairs: (product ID string, average rating)
        std::vector<std::pair<std::string,float>> allResults;
        allResults.reserve(nextProductID);
        for (int i = 0; i < nextProductID; ++i) {
            if (h_totalCounts[i] > 0) { // Only include products with at least one review
                allResults.emplace_back(productIDIndexToString[i], // Get product ID string from index
                                        h_totalRatings[i] / h_totalCounts[i]); // Calculate average rating
            }
        }

        // Sort the results vector in descending order of average rating
        std::sort(allResults.begin(), allResults.end(),
                  [](auto &a, auto &b){ return a.second > b.second; }); // Lambda for comparison

        // Print the top 10 products to standard output
        std::cout << "\nTop 10 Rated Products:\n";
        for (int i = 0; i < 10 && i < static_cast<int>(allResults.size()); ++i) {
            const auto &pr = allResults[i]; // Get the pair (ID, avg_rating)
            // Look up the review count using the product ID map
            int count = h_totalCounts[ productIDMap[pr.first] ];
            std::cout << "Product ID: " << pr.first
                      << ", Avg Rating: " << pr.second
                      << " (Reviews: " << count << ")\n";
        }

        // Write all calculated average ratings to an output file
        std::ofstream outFile("average_ratings.txt");
        if (outFile) {
            for (const auto &pr : allResults) {
                int count = h_totalCounts[ productIDMap[pr.first] ];
                outFile << pr.first // Product ID
                        << ": " << pr.second // Average Rating
                        << " (Reviews: " << count << ")\n"; // Review Count
            }
            outFile.close(); // Close the output file
        } else {
            std::cerr << "Failed to open average_ratings.txt for writing\n";
        }
    } else {
        std::cout << "No product data processed.\n";
    }

    // --- Cleanup ---
    // Free all allocated GPU memory
    cudaFree(d_totalRatings); // Free global arrays (if allocated)
    cudaFree(d_totalCounts);
    cudaFree(d_chunkProductIndices); // Free chunk buffers
    cudaFree(d_chunkRatings);

    // Destroy CUDA events
    cudaEventDestroy(gpuStart);
    cudaEventDestroy(gpuStop);

    // Stop overall wall-clock timer
    auto wallStop = std::chrono::high_resolution_clock::now();
    double wallSec = std::chrono::duration<double>(wallStop - wallStart).count();

    // --- Timing Summary Output ---
    std::cout << "\n=== Timing Summary ===\n";
    std::cout << "Host parsing time:      " << hostParseSec       << " s\n";
    std::cout << "GPU time:               " << (gpuMsTotal/1000.0) << " s\n"; // Convert ms to s
    std::cout << "End-to-end wall time:   " << wallSec            << " s\n";

    return 0; // Indicate successful execution
}
