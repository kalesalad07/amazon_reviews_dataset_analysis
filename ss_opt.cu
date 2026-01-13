#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cuda_runtime.h>
#include "cJSON.h" // For parsing JSON reviews
#include <iomanip> // For std::fixed and std::setprecision
#include <numeric> // For std::sort with pairs
#include <stdexcept> // Potentially needed if using std::vector::resize extensively

// --- Constants ---
// Adjust CHUNK_SIZE based on available HOST and GPU memory.
#define CHUNK_SIZE 131072 // Increased chunk size, adjust as needed

// --- Helper Functions ---

// Basic tokenization: lowercase, keep only alphanumeric, split by space
std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current_token;
    for (char ch : text) {
        if (std::isalnum(ch)) {
            current_token += std::tolower(ch);
        } else if (std::isspace(ch) || std::ispunct(ch)) { // Treat punctuation as space
            if (!current_token.empty()) {
                tokens.push_back(current_token);
                current_token.clear();
            }
        }
    }
    if (!current_token.empty()) {
        tokens.push_back(current_token);
    }
    return tokens;
}

// --- CUDA Kernel (Modified for CSR) ---

// Kernel to perform sparse matrix-vector multiplication for a chunk using CSR format:
// sentiment_scores = frequency_matrix * lexicon_scores
__global__ void calculateSentimentScoresKernelCSR(const int* csrRowPtr,       // CSR Row Pointers (numReviewsInChunk + 1)
                                                  const int* csrColInd,       // CSR Column Indices (nnz)
                                                  const float* csrVal,        // CSR Values (frequencies) (nnz) - Use float
                                                  const float* lexiconScores, // Full lexicon scores (NumLexiconWords)
                                                  float* sentimentScores,     // Output scores for the chunk (numReviewsInChunk)
                                                  int numReviewsInChunk) {
    int reviewIndex = blockIdx.x * blockDim.x + threadIdx.x; // Global thread index maps to review index

    if (reviewIndex < numReviewsInChunk) {
        float score = 0.0f;
        // __ldg is often beneficial for read-only, cached data like row pointers
        int rowStart = __ldg(&csrRowPtr[reviewIndex]);
        int rowEnd = __ldg(&csrRowPtr[reviewIndex + 1]);

        // Iterate through the non-zero elements of the current review's row
        for (int k = rowStart; k < rowEnd; ++k) {
            // Consider using __ldg for csrColInd and csrVal if access patterns are suitable
            // and profiling shows benefit. Requires const qualifier.
            int wordIndex = csrColInd[k];   // Get the lexicon word index (column)
            float frequency = csrVal[k];    // Get the frequency (value)
            // Lexicon scores are read repeatedly; __ldg might help here too.
            score += frequency * __ldg(&lexiconScores[wordIndex]); // Multiply frequency by lexicon score
        }
        sentimentScores[reviewIndex] = score;
    }
}


// --- Error Handling Macro ---
#define CUDA_CHECK(call)                                                    \
do {                                                                        \
    cudaError_t err = call;                                                 \
    if (err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA Error in %s at line %d: %s\n",                \
                __FILE__, __LINE__, cudaGetErrorString(err));               \
        exit(EXIT_FAILURE);                                                 \
    }                                                                       \
} while (0)

// --- Main Function ---
int main(int argc, char *argv[]) {
    auto start_time_total = std::chrono::high_resolution_clock::now();

    // --- Configuration ---
    std::string lexiconFilename = "vader_lexicon.txt";
    std::string reviewsFilename = "Electronics_5.json"; // Default input file
    std::string outputFilename = "sentiment_scores_opt.txt"; // Output name for this file

    if (argc > 1) {
        reviewsFilename = argv[1];
    }

    std::cout << "Sentiment Analysis Started (Optimized CSR Kernel with Streams & Memory Reuse)" << std::endl;
    std::cout << "Using lexicon file: " << lexiconFilename << std::endl;
    std::cout << "Using reviews file: " << reviewsFilename << std::endl;
    std::cout << "Outputting scores to: " << outputFilename << std::endl;
    std::cout << "Processing in chunks of size: " << CHUNK_SIZE << std::endl;

    // --- Timing Variables ---
    cudaEvent_t gpuStart, gpuStop;
    float gpuMsTotal = 0.0f;
    double hostPrepSec = 0.0; // Accumulator for host prep time
    CUDA_CHECK(cudaEventCreate(&gpuStart));
    CUDA_CHECK(cudaEventCreate(&gpuStop));

    // --- 1. Load Lexicon (Host) ---
    auto start_lexicon = std::chrono::high_resolution_clock::now();
    std::unordered_map<std::string, int> lexiconWordToIndex;
    std::vector<float> h_lexiconScores; // Keep lexicon scores on host for potential reuse if needed
    std::ifstream lexiconFile(lexiconFilename);
    std::string line;
    int wordIndex = 0;

    if (!lexiconFile.is_open()) {
        std::cerr << "Error: Could not open lexicon file: " << lexiconFilename << std::endl;
        CUDA_CHECK(cudaEventDestroy(gpuStart)); // Cleanup events on error
        CUDA_CHECK(cudaEventDestroy(gpuStop));
        return EXIT_FAILURE;
    }

    while (std::getline(lexiconFile, line)) {
        std::stringstream ss(line);
        std::string word;
        float score;
        if (std::getline(ss, word, '\t') && (ss >> score)) {
            if (lexiconWordToIndex.find(word) == lexiconWordToIndex.end()) {
                lexiconWordToIndex[word] = wordIndex++;
                h_lexiconScores.push_back(score);
            }
        }
    }
    lexiconFile.close();
    int numLexiconWords = h_lexiconScores.size();
    if (numLexiconWords == 0) {
        std::cerr << "Error: No words loaded from lexicon." << std::endl;
        CUDA_CHECK(cudaEventDestroy(gpuStart)); // Cleanup events on error
        CUDA_CHECK(cudaEventDestroy(gpuStop));
        return EXIT_FAILURE;
    }
    auto end_lexicon = std::chrono::high_resolution_clock::now();
    auto duration_lexicon = std::chrono::duration_cast<std::chrono::milliseconds>(end_lexicon - start_lexicon);
    std::cout << "Loaded " << numLexiconWords << " words from lexicon (" << duration_lexicon.count() << " ms)." << std::endl;

    // --- 2. Allocate Lexicon Scores on GPU (Once) ---
    float *d_lexiconScores = nullptr;
    size_t lexiconSizeGPU = numLexiconWords * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_lexiconScores, lexiconSizeGPU));
    // Use default stream (stream 0) for this one-time transfer
    CUDA_CHECK(cudaMemcpy(d_lexiconScores, h_lexiconScores.data(), lexiconSizeGPU, cudaMemcpyHostToDevice));
    std::cout << "Lexicon scores transferred to GPU." << std::endl;

    // --- Initialize CUDA Stream ---
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // --- 3. Process Reviews in Chunks ---
    std::ifstream reviewsFile(reviewsFilename);
    if (!reviewsFile.is_open()) {
        std::cerr << "Error: Could not open reviews file: " << reviewsFilename << std::endl;
        cudaFree(d_lexiconScores);
        cudaStreamDestroy(stream);
        CUDA_CHECK(cudaEventDestroy(gpuStart));
        CUDA_CHECK(cudaEventDestroy(gpuStop));
        return EXIT_FAILURE;
    }

    std::ofstream outFile(outputFilename); // Open output file (overwrite mode initially)
    if (!outFile.is_open()) {
        std::cerr << "Error: Could not open output file: " << outputFilename << std::endl;
        cudaFree(d_lexiconScores);
        reviewsFile.close();
        cudaStreamDestroy(stream);
        CUDA_CHECK(cudaEventDestroy(gpuStart));
        CUDA_CHECK(cudaEventDestroy(gpuStop));
        return EXIT_FAILURE;
    }
    outFile << std::fixed << std::setprecision(4); // Set format for output scores

    // --- Host Memory (Declare outside loop for reuse) ---
    std::vector<std::string> reviewChunkTexts;
    reviewChunkTexts.reserve(CHUNK_SIZE);
    std::vector<int> h_csrRowPtr;
    std::vector<int> h_csrColInd;
    std::vector<float> h_csrVal;
    std::vector<float> h_chunkSentimentScores; // Host buffer for results

    // --- Device Memory (Declare pointers outside loop for reuse) ---
    int* d_csrRowPtr = nullptr;
    int* d_csrColInd = nullptr;
    float* d_csrVal = nullptr;
    float* d_chunkSentimentScores = nullptr;

    // --- Track Allocated Sizes (Device) ---
    size_t allocatedRowPtrSizeGPU = 0;
    size_t allocatedColIndSizeGPU = 0;
    size_t allocatedValSizeGPU = 0;
    size_t allocatedResultSizeGPU = 0;

    long long totalReviewsProcessed = 0;
    int chunkCount = 0;

    while (std::getline(reviewsFile, line)) {
        if (line.empty()) continue;

        // Extract review text using cJSON
        cJSON *json = cJSON_Parse(line.c_str());
        std::string reviewTextStr;
        if (json) {
            cJSON *reviewTextJson = cJSON_GetObjectItem(json, "reviewText");
            if (!reviewTextJson) {
                reviewTextJson = cJSON_GetObjectItem(json, "summary"); // Fallback
            }
            if (cJSON_IsString(reviewTextJson) && reviewTextJson->valuestring != NULL) {
                reviewTextStr = reviewTextJson->valuestring;
            }
            cJSON_Delete(json);
        }

        if (!reviewTextStr.empty()) {
            reviewChunkTexts.push_back(reviewTextStr);
        }

        // Process the chunk when it's full or if it's the last line
        if (reviewChunkTexts.size() >= CHUNK_SIZE || (reviewsFile.peek() == EOF && !reviewChunkTexts.empty())) {
            if (reviewChunkTexts.empty()) continue; // Skip if last read resulted in empty chunk

            chunkCount++;
            int numReviewsInChunk = reviewChunkTexts.size();
            std::cout << "Processing Chunk " << chunkCount << " (" << numReviewsInChunk << " reviews)..." << std::endl;

            // --- 3a. Build Chunk Frequency Matrix in CSR Format (Host) ---
            auto start_host_chunk_prep = std::chrono::high_resolution_clock::now(); // Start host timing for this chunk
            // Clear host vectors for reuse
            h_csrRowPtr.clear();
            h_csrColInd.clear();
            h_csrVal.clear();
            // Resize row pointer vector (always needed)
            h_csrRowPtr.resize(numReviewsInChunk + 1, 0);

            // Reserve approximate space (heuristic, done each chunk as NNZ varies)
            h_csrColInd.reserve((size_t)numReviewsInChunk * 50);
            h_csrVal.reserve((size_t)numReviewsInChunk * 50);

            int currentNNZ = 0; // Number of non-zero elements in this chunk
            for (int i = 0; i < numReviewsInChunk; ++i) {
                h_csrRowPtr[i] = currentNNZ; // Mark start of current row

                std::unordered_map<int, int> wordFreqMap; // Local map per review
                std::vector<std::string> tokens = tokenize(reviewChunkTexts[i]);
                for (const std::string& token : tokens) {
                    auto it = lexiconWordToIndex.find(token);
                    if (it != lexiconWordToIndex.end()) {
                        wordFreqMap[it->second]++;
                    }
                }

                std::vector<std::pair<int, int>> sortedFreqs(wordFreqMap.begin(), wordFreqMap.end());
                std::sort(sortedFreqs.begin(), sortedFreqs.end());

                for (const auto& pair : sortedFreqs) {
                    h_csrColInd.push_back(pair.first);
                    h_csrVal.push_back(static_cast<float>(pair.second));
                    currentNNZ++;
                }
            }
            h_csrRowPtr[numReviewsInChunk] = currentNNZ; // Mark end of the last row

            auto end_host_chunk_prep = std::chrono::high_resolution_clock::now(); // End host timing
            hostPrepSec += std::chrono::duration<double>(end_host_chunk_prep - start_host_chunk_prep).count(); // Accumulate host time

            if (currentNNZ == 0) {
                std::cout << "  Skipping chunk " << chunkCount << " due to zero non-zero elements." << std::endl;
                reviewChunkTexts.clear(); // Prepare for next chunk
                continue;
            }

            // --- 3b. Allocate/Reallocate Chunk Memory on GPU (CSR format) ---
            size_t rowPtrSizeGPU = h_csrRowPtr.size() * sizeof(int);
            size_t colIndSizeGPU = h_csrColInd.size() * sizeof(int);
            size_t valSizeGPU = h_csrVal.size() * sizeof(float);
            size_t resultSizeGPU = numReviewsInChunk * sizeof(float);

            // Reallocate RowPtr if needed
            if (rowPtrSizeGPU > allocatedRowPtrSizeGPU) {
                if (d_csrRowPtr) CUDA_CHECK(cudaFree(d_csrRowPtr));
                CUDA_CHECK(cudaMalloc(&d_csrRowPtr, rowPtrSizeGPU));
                allocatedRowPtrSizeGPU = rowPtrSizeGPU;
            }
            // Reallocate ColInd if needed
            if (colIndSizeGPU > allocatedColIndSizeGPU) {
                if (d_csrColInd) CUDA_CHECK(cudaFree(d_csrColInd));
                CUDA_CHECK(cudaMalloc(&d_csrColInd, colIndSizeGPU));
                allocatedColIndSizeGPU = colIndSizeGPU;
            }
            // Reallocate Val if needed
            if (valSizeGPU > allocatedValSizeGPU) {
                if (d_csrVal) CUDA_CHECK(cudaFree(d_csrVal));
                CUDA_CHECK(cudaMalloc(&d_csrVal, valSizeGPU));
                allocatedValSizeGPU = valSizeGPU;
            }
            // Reallocate Result buffer if needed
            if (resultSizeGPU > allocatedResultSizeGPU) {
                if (d_chunkSentimentScores) CUDA_CHECK(cudaFree(d_chunkSentimentScores));
                CUDA_CHECK(cudaMalloc(&d_chunkSentimentScores, resultSizeGPU));
                allocatedResultSizeGPU = resultSizeGPU;
            }

            // Resize host result buffer
            h_chunkSentimentScores.resize(numReviewsInChunk);

            // --- 3c. Transfer Chunk CSR Matrix to GPU (Async) ---
            CUDA_CHECK(cudaMemcpyAsync(d_csrRowPtr, h_csrRowPtr.data(), rowPtrSizeGPU, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_csrColInd, h_csrColInd.data(), colIndSizeGPU, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_csrVal, h_csrVal.data(), valSizeGPU, cudaMemcpyHostToDevice, stream));

            // --- 3d. Launch Kernel (Async) ---
            int blockSize = 256; // Typical block size, can be tuned
            int numBlocks = (numReviewsInChunk + blockSize - 1) / blockSize;

            CUDA_CHECK(cudaEventRecord(gpuStart, stream)); // Start GPU timer for this chunk

            // Launch the CSR-based kernel on the stream
            calculateSentimentScoresKernelCSR<<<numBlocks, blockSize, 0, stream>>>(d_csrRowPtr,
                                                                                   d_csrColInd,
                                                                                   d_csrVal,
                                                                                   d_lexiconScores, // Read-only, okay from default stream mem
                                                                                   d_chunkSentimentScores,
                                                                                   numReviewsInChunk);

            CUDA_CHECK(cudaGetLastError()); // Check for launch errors immediately after launch

            // --- 3e. Copy Results Back (Async) ---
            CUDA_CHECK(cudaMemcpyAsync(h_chunkSentimentScores.data(), d_chunkSentimentScores, resultSizeGPU, cudaMemcpyDeviceToHost, stream));

            // --- Record GPU Stop Event ---
            CUDA_CHECK(cudaEventRecord(gpuStop, stream));

            // --- 3f. Synchronize, Calculate GPU Time, and Write Chunk Results ---
            CUDA_CHECK(cudaEventSynchronize(gpuStop));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, gpuStart, gpuStop)); // Get elapsed GPU time for the chunk
            gpuMsTotal += ms; // Accumulate GPU time

            CUDA_CHECK(cudaStreamSynchronize(stream)); // Ensure D->H copy is complete

            // Write results to file
            for (int i = 0; i < numReviewsInChunk; ++i) {
                outFile << h_chunkSentimentScores[i] << "\n";
            }

            totalReviewsProcessed += numReviewsInChunk;
            reviewChunkTexts.clear(); // Prepare host review text buffer for next chunk
            std::cout << "  Chunk " << chunkCount << " finished processing and writing. Total reviews processed: " << totalReviewsProcessed << std::endl;
        }
    }

    reviewsFile.close();
    outFile.close();

    std::cout << "\nFinished processing all chunks." << std::endl;
    std::cout << "Total reviews analyzed: " << totalReviewsProcessed << std::endl;

    // --- 4. Cleanup & Timing End ---
    if (d_csrRowPtr) CUDA_CHECK(cudaFree(d_csrRowPtr));
    if (d_csrColInd) CUDA_CHECK(cudaFree(d_csrColInd));
    if (d_csrVal) CUDA_CHECK(cudaFree(d_csrVal));
    if (d_chunkSentimentScores) CUDA_CHECK(cudaFree(d_chunkSentimentScores));
    CUDA_CHECK(cudaFree(d_lexiconScores)); // Free the lexicon scores GPU memory

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaEventDestroy(gpuStart));
    CUDA_CHECK(cudaEventDestroy(gpuStop));

    auto end_time_total = std::chrono::high_resolution_clock::now();
    double wallSec = std::chrono::duration<double>(end_time_total - start_time_total).count();

    // --- Print Timing Summary ---
    std::cout << "\n=== Timing Summary ===\n";
    std::cout << "Host preparation time:  " << std::fixed << std::setprecision(3) << hostPrepSec         << " s\n";
    std::cout << "GPU kernel time:        " << std::fixed << std::setprecision(3) << (gpuMsTotal/1000.0) << " s\n";
    std::cout << "End-to-end wall time:   " << std::fixed << std::setprecision(3) << wallSec             << " s\n";

    return 0;
}