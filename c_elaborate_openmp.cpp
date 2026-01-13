#include <iostream>        // For standard input/output operations (cout, cerr)
#include <fstream>         // For file stream operations (ifstream, ofstream)
#include <string>          // For using the string class
#include <unordered_map>   // For using hash maps (reviewerID -> count)
#include <vector>          // For dynamic arrays (storing reviewer IDs, texts, etc.)
#include <sstream>         // Used indirectly (not directly used here)
#include <iterator>        // Used indirectly (not directly used here)
#include <cctype>          // For character handling functions like std::isspace
#include <omp.h>           // For OpenMP directives and timing functions (omp_get_wtime)
#include "cJSON.h"         // For parsing JSON data from the input file

// Directives to make the following function available on the GPU device
#pragma omp declare target
/**
 * @brief Counts the number of words in a null-terminated C-style string.
 *        This version is intended to run on the target device (GPU).
 *        Words are separated by whitespace characters.
 * @param text The input C-style string.
 * @return The total number of words found in the string.
 */
int countWordsC(const char *text) {
    int count = 0;       // Initialize word count
    bool inWord = false; // Flag to track if currently inside a word
    // Iterate through the string character by character until null terminator
    for (const char *p = text; *p; ++p) {
        // Check if the character is not whitespace
        if (!std::isspace(static_cast<unsigned char>(*p))) { // Cast for safety with isspace
            // If not currently in a word, it means a new word has started
            if (!inWord) {
                count++;        // Increment word count
                inWord = true;  // Set flag to indicate we are now in a word
            }
        } else {
            // If the character is whitespace, we are no longer in a word
            inWord = false;
        }
    }
    return count; // Return the final word count
}
// End of GPU device region for countWordsC
#pragma omp end declare target

/**
 * @brief Main function: Reads Amazon reviews, uses OpenMP target offload
 *        to count words in review texts on the GPU, identifies "elaborate"
 *        reviews (>50 words), aggregates counts per reviewer on the CPU,
 *        and outputs reviewers with at least 5 elaborate reviews.
 *        Prints timing information for different stages.
 */
int main(int argc, char *argv[]) {
    // Start total execution timer using OpenMP's high-resolution timer
    double t_start = omp_get_wtime();

    // Determine input filename: use default or get from command-line argument
    std::string filename = "Electronics_5.json"; // Default input file
    if (argc > 1) filename = argv[1]; // Use filename provided as the first argument

    // Open the input file
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filename << std::endl;
        return EXIT_FAILURE; // Exit if file cannot be opened
    }

    // Data structures
    std::unordered_map<std::string, int> elaborateReviewCounts; // Maps reviewerID -> count of their elaborate reviews
    std::vector<std::string> reviewersList;  // Stores reviewer IDs in order
    std::vector<std::string> reviewTexts;    // Stores corresponding review texts
    std::string line;                        // Buffer for reading lines

    // --- Stage 1: Read reviews from file and parse JSON (Sequential on Host) ---
    double t_read_start = omp_get_wtime();
    while (std::getline(file, line)) { // Read file line by line
        if (line.empty()) continue; // Skip empty lines
        // Parse the JSON line
        cJSON *json = cJSON_Parse(line.c_str());
        if (!json) continue; // Skip if JSON parsing fails

        // Extract reviewerID and reviewText
        cJSON *rid = cJSON_GetObjectItem(json, "reviewerID");
        cJSON *rt = cJSON_GetObjectItem(json, "reviewText");

        // Check if fields exist and are strings, then store them
        if (cJSON_IsString(rid) && cJSON_IsString(rt)) {
            reviewersList.emplace_back(rid->valuestring);
            reviewTexts.emplace_back(rt->valuestring);
        }
        // Free cJSON object
        cJSON_Delete(json);
    }
    file.close(); // Close the input file
    double t_read_end = omp_get_wtime();

    int n = reviewTexts.size(); // Total number of reviews read
    // Vector to store flags indicating if a review is elaborate (1) or not (0)
    std::vector<int> isElaborate(n, 0);

    // --- Stage 2: Prepare data for GPU offload ---
    // Create a vector of C-style string pointers needed for OpenMP target mapping
    // as std::string objects cannot be directly mapped.
    std::vector<const char*> cstrs(n);
    for (int i = 0; i < n; ++i) {
        cstrs[i] = reviewTexts[i].c_str(); // Get pointer to the internal C-string of each std::string
    }

    // Get raw pointers to the underlying data of vectors for mapping
    const char **cstr_ptr = cstrs.data(); // Pointer to the array of C-string pointers
    int *elab_ptr = isElaborate.data();   // Pointer to the array of integers (results)

    // --- Stage 3: GPU Offload - Count words in parallel ---
    double t_gpu_start = omp_get_wtime();
    // Target directive: Offload the following region to the default target device (GPU)
    // teams distribute: Distribute loop iterations among teams of threads on the device
    // parallel for: Parallelize the loop iterations within each team
    // map(to: ...): Map the array of C-string pointers (read-only) to the device
    // map(from: ...): Map the result array back from the device after computation
    #pragma omp target teams distribute parallel for map(to: cstr_ptr[0:n]) map(from: elab_ptr[0:n])
    for (int i = 0; i < n; ++i) {
        // This code runs on the GPU
        // Call the device version of countWordsC for each review text pointer
        // Store 1 if word count > 50, otherwise 0
        elab_ptr[i] = (countWordsC(cstr_ptr[i]) > 50) ? 1 : 0;
    }
    // End of GPU offload region. Data in elab_ptr is now updated on the host.
    double t_gpu_end = omp_get_wtime();

    // --- Stage 4: Aggregate results on CPU (Sequential) ---
    double t_agg_start = omp_get_wtime();
    // Iterate through the results from the GPU
    for (int i = 0; i < n; ++i) {
        // If the review at index i was marked as elaborate by the GPU
        if (isElaborate[i]) {
            // Increment the count for the corresponding reviewer ID in the map
            elaborateReviewCounts[reviewersList[i]]++;
        }
    }
    double t_agg_end = omp_get_wtime();

    // --- Stage 5: Filter reviewers (Sequential on CPU) ---
    std::vector<std::string> result; // Vector to store the final list of reviewer IDs
    // Iterate through the map of reviewer counts
    for (auto const& [reviewerID, count] : elaborateReviewCounts) { // C++17 structured binding
        // Check if the reviewer's elaborate review count meets the threshold (>= 5)
        if (count >= 5) {
            result.push_back(reviewerID); // Add the reviewer ID to the result list
        }
    }

    // --- Stage 6: Output results (Sequential on CPU) ---
    std::cout << "Reviewers with at least 5 elaborate reviews:\n";
    // Print the results to the console
    for (const auto &r : result) {
        // Output reviewer ID and their elaborate review count
        std::cout << r << " (" << elaborateReviewCounts[r] << ")\n";
    }

    // --- Stage 7: Save results to file (Sequential on CPU) ---
    std::ofstream out("elaborate_reviewers_omp.txt"); // Open output file
    // Write the results to the file
    for (const auto &r : result) {
        // Output reviewer ID and count, separated by space
        out << r << " " << elaborateReviewCounts[r] << "\n";
    }
    out.close(); // Close the output file

    // Stop the total execution timer
    double t_end = omp_get_wtime();

    // --- Timing Summary ---
    std::cout << "\nTiming (seconds):\n";
    std::cout << "  Total runtime: " << (t_end - t_start) << "\n";         // Total execution time
    std::cout << "  Read parsing:  " << (t_read_end - t_read_start) << "\n"; // Time for reading and parsing JSON
    std::cout << "  GPU count:     " << (t_gpu_end - t_gpu_start) << "\n";   // Time for GPU word counting (includes data transfer)
    std::cout << "  Aggregation:   " << (t_agg_end - t_agg_start) << "\n"; // Time for aggregating results on CPU

    return EXIT_SUCCESS; // Indicate successful execution
}
