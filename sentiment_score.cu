#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <chrono> // Include chrono
#include <cuda_runtime.h>
#include "cJSON.h" // For parsing JSON reviews
#include <iomanip> // For std::fixed and std::setprecision
#include <stdexcept> // For std::bad_alloc

// --- Constants ---
#define CHUNK_SIZE 131072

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

// --- CUDA Kernel ---

// Kernel to perform matrix-vector multiplication for a chunk:
// sentiment_scores = frequency_matrix * lexicon_scores
__global__ void calculateSentimentScoresKernel(const int* frequencyMatrix, // Chunk's matrix (ChunkSize x NumLexiconWords)
                                               const float* lexiconScores, // Full lexicon scores (NumLexiconWords)
                                               float* sentimentScores,     // Output scores for the chunk (ChunkSize)
                                               int numReviewsInChunk,
                                               int numLexiconWords) {
    int reviewIndex = blockIdx.x * blockDim.x + threadIdx.x; // Index within the current chunk

    if (reviewIndex < numReviewsInChunk) {
        float score = 0.0f;
        // Calculate dot product for the current review row in the chunk matrix
        size_t row_start_index = (size_t)reviewIndex * numLexiconWords; // Use size_t for large offsets
        for (int wordIndex = 0; wordIndex < numLexiconWords; ++wordIndex) {
            int frequency = frequencyMatrix[row_start_index + wordIndex];
            if (frequency != 0) {
                 score += frequency * lexiconScores[wordIndex];
            }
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
    auto start_time_total = std::chrono::high_resolution_clock::now(); // Wall clock start

    // --- Configuration ---
    std::string lexiconFilename = "vader_lexicon.txt";
    std::string reviewsFilename = "Electronics_5.json"; // Default input file
    std::string outputFilename = "sentiment_scores1.txt";

    if (argc > 1) {
        reviewsFilename = argv[1];
    }

    std::cout << "Sentiment Analysis Started (Dense Matrix Kernel)" << std::endl; // Updated description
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
    // (Lexicon loading is timed as part of overall host prep before the loop)
    auto start_lexicon = std::chrono::high_resolution_clock::now();
    std::unordered_map<std::string, int> lexiconWordToIndex;
    std::vector<float> h_lexiconScores;
    std::ifstream lexiconFile(lexiconFilename);
    std::string line;
    int wordIndex = 0;

    if (!lexiconFile.is_open()) {
        std::cerr << "Error: Could not open lexicon file: " << lexiconFilename << std::endl;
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
    CUDA_CHECK(cudaMemcpy(d_lexiconScores, h_lexiconScores.data(), lexiconSizeGPU, cudaMemcpyHostToDevice));
    std::cout << "Lexicon scores transferred to GPU." << std::endl;

    // --- 3. Process Reviews in Chunks ---
    std::ifstream reviewsFile(reviewsFilename);
    if (!reviewsFile.is_open()) {
        std::cerr << "Error: Could not open reviews file: " << reviewsFilename << std::endl;
        cudaFree(d_lexiconScores);
        CUDA_CHECK(cudaEventDestroy(gpuStart));
        CUDA_CHECK(cudaEventDestroy(gpuStop));
        return EXIT_FAILURE;
    }

    std::ofstream outFile(outputFilename); // Open output file (overwrite mode initially)
     if (!outFile.is_open()) {
        std::cerr << "Error: Could not open output file: " << outputFilename << std::endl;
        cudaFree(d_lexiconScores);
        reviewsFile.close();
        CUDA_CHECK(cudaEventDestroy(gpuStart));
        CUDA_CHECK(cudaEventDestroy(gpuStop));
        return EXIT_FAILURE;
    }
    outFile << std::fixed << std::setprecision(4); // Set format for output scores

    std::vector<std::string> reviewChunkTexts;
    reviewChunkTexts.reserve(CHUNK_SIZE);
    long long totalReviewsProcessed = 0;
    int chunkCount = 0;
    // auto start_processing = std::chrono::high_resolution_clock::now(); // Moved timing inside loop

    while (std::getline(reviewsFile, line)) {
        if (line.empty()) continue;

        // Extract review text using cJSON
        cJSON *json = cJSON_Parse(line.c_str());
        std::string reviewTextStr;
        if (json) {
            // --- Adjust this field name if your JSON is different ---
            cJSON *reviewTextJson = cJSON_GetObjectItem(json, "reviewText");
            if (!reviewTextJson) {
                 reviewTextJson = cJSON_GetObjectItem(json, "summary"); // Example fallback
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
        if (reviewChunkTexts.size() >= CHUNK_SIZE || (reviewsFile.peek() == EOF && !reviewChunkTexts.empty())) { // Check EOF after adding
             if (reviewChunkTexts.empty()) continue; // Skip if last read resulted in empty chunk

            chunkCount++;
            int numReviewsInChunk = reviewChunkTexts.size();
            std::cout << "Processing Chunk " << chunkCount << " (" << numReviewsInChunk << " reviews)..." << std::endl;

            // --- 3a. Build Chunk Frequency Matrix (Host) ---
            auto start_host_chunk_prep = std::chrono::high_resolution_clock::now(); // Start host timing for this chunk
            std::vector<int> h_chunkFrequencyMatrix;
            size_t chunkMatrixSizeHost = (size_t)numReviewsInChunk * numLexiconWords;
             try {
                 h_chunkFrequencyMatrix.resize(chunkMatrixSizeHost, 0); // Initialize with zeros
             } catch (const std::bad_alloc& e) {
                 std::cerr << "Error: Failed to allocate host memory for chunk frequency matrix ("
                           << chunkMatrixSizeHost * sizeof(int) / (1024*1024) << " MB). Reduce CHUNK_SIZE. Details: " << e.what() << std::endl;
                 exit(EXIT_FAILURE);
             }


            for (int i = 0; i < numReviewsInChunk; ++i) {
                std::vector<std::string> tokens = tokenize(reviewChunkTexts[i]);
                for (const std::string& token : tokens) {
                    auto it = lexiconWordToIndex.find(token);
                    if (it != lexiconWordToIndex.end()) {
                        int wIndex = it->second;
                        h_chunkFrequencyMatrix[(size_t)i * numLexiconWords + wIndex]++;
                    }
                }
            }
            auto end_host_chunk_prep = std::chrono::high_resolution_clock::now(); // End host timing
            hostPrepSec += std::chrono::duration<double>(end_host_chunk_prep - start_host_chunk_prep).count(); // Accumulate host time
            // std::cout << "  Built host frequency matrix (" << duration_host_matrix.count() << " ms)." << std::endl;


            // --- 3b. Allocate Chunk Memory on GPU ---
            int *d_chunkFrequencyMatrix = nullptr;
            float *d_chunkSentimentScores = nullptr;
            size_t chunkMatrixSizeGPU = chunkMatrixSizeHost * sizeof(int);
            size_t chunkResultSizeGPU = numReviewsInChunk * sizeof(float);

            CUDA_CHECK(cudaMalloc(&d_chunkFrequencyMatrix, chunkMatrixSizeGPU));
            CUDA_CHECK(cudaMalloc(&d_chunkSentimentScores, chunkResultSizeGPU));

            // --- 3c. Transfer Chunk Matrix to GPU ---
            // Note: Transfers are not explicitly timed here but are part of the wall clock time.
            // For more detailed profiling, events could wrap these too.
            CUDA_CHECK(cudaMemcpy(d_chunkFrequencyMatrix, h_chunkFrequencyMatrix.data(), chunkMatrixSizeGPU, cudaMemcpyHostToDevice));
            // auto end_transfer = std::chrono::high_resolution_clock::now();
            // auto duration_transfer = std::chrono::duration_cast<std::chrono::milliseconds>(end_transfer - start_transfer);
            // std::cout << "  Transferred chunk matrix to GPU (" << duration_transfer.count() << " ms)." << std::endl;

            // Optional: Free host matrix memory early if needed
            // std::vector<int>().swap(h_chunkFrequencyMatrix);


            // --- 3d. Launch Kernel ---
            int blockSize = 256;
            int numBlocks = (numReviewsInChunk + blockSize - 1) / blockSize;

            CUDA_CHECK(cudaEventRecord(gpuStart)); // Start GPU timer

            calculateSentimentScoresKernel<<<numBlocks, blockSize>>>(d_chunkFrequencyMatrix,
                                                                    d_lexiconScores,
                                                                    d_chunkSentimentScores,
                                                                    numReviewsInChunk,
                                                                    numLexiconWords);

            CUDA_CHECK(cudaGetLastError()); // Check for launch errors
            CUDA_CHECK(cudaEventRecord(gpuStop)); // Stop GPU timer
            CUDA_CHECK(cudaEventSynchronize(gpuStop)); // Wait for kernel and timer to complete
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, gpuStart, gpuStop)); // Get elapsed GPU time
            gpuMsTotal += ms; // Accumulate GPU time
            // auto end_kernel = std::chrono::high_resolution_clock::now();
            // auto duration_kernel = std::chrono::duration_cast<std::chrono::milliseconds>(end_kernel - start_kernel);
            // std::cout << "  Kernel execution finished (" << duration_kernel.count() << " ms)." << std::endl;


            // --- 3e. Copy Results Back ---
            std::vector<float> h_chunkSentimentScores(numReviewsInChunk);
            CUDA_CHECK(cudaMemcpy(h_chunkSentimentScores.data(), d_chunkSentimentScores, chunkResultSizeGPU, cudaMemcpyDeviceToHost));

            // --- 3f. Write Chunk Results to File ---
            for (int i = 0; i < numReviewsInChunk; ++i) {
                outFile << h_chunkSentimentScores[i] << "\n"; // Use \n for better performance
            }

            // --- 3g. Cleanup Chunk GPU Memory ---
            CUDA_CHECK(cudaFree(d_chunkFrequencyMatrix));
            CUDA_CHECK(cudaFree(d_chunkSentimentScores));

            totalReviewsProcessed += numReviewsInChunk;
            reviewChunkTexts.clear(); // Prepare for next chunk
            std::cout << "  Chunk " << chunkCount << " finished. Total reviews processed: " << totalReviewsProcessed << std::endl;

        } // End of chunk processing block
    } // End of file reading loop

    reviewsFile.close();
    outFile.close();

    // auto end_processing = std::chrono::high_resolution_clock::now(); // Wall clock end is at the very end
    // auto duration_processing = std::chrono::duration_cast<std::chrono::seconds>(end_processing - start_processing);
    std::cout << "\nFinished processing all chunks." << std::endl;
    std::cout << "Total reviews analyzed: " << totalReviewsProcessed << std::endl;
    // std::cout << "Review processing time: " << duration_processing.count() << " s" << std::endl; // Replaced by detailed timing


    // --- 4. Cleanup & Timing End ---
    // Free final allocated device memory
    CUDA_CHECK(cudaFree(d_lexiconScores));

    // Destroy the events
    CUDA_CHECK(cudaEventDestroy(gpuStart));
    CUDA_CHECK(cudaEventDestroy(gpuStop));

    auto end_time_total = std::chrono::high_resolution_clock::now(); // Wall clock end
    double wallSec = std::chrono::duration<double>(end_time_total - start_time_total).count();

    // --- Print Timing Summary ---
    std::cout << "\n=== Timing Summary ===\n";
    std::cout << "Host preparation time:  " << hostPrepSec         << " s\n";
    std::cout << "GPU kernel time:        " << (gpuMsTotal/1000.0) << " s\n";
    std::cout << "End-to-end wall time:   " << wallSec             << " s\n";
    // std::cout << "\nTotal execution time: " << duration_total.count() << " ms" << std::endl; // Replaced by wallSec

    return 0;
}