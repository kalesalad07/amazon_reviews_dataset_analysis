#include <iostream>        // For standard input/output operations (like cout, cerr)
#include <fstream>         // For file stream operations (like ifstream, ofstream)
#include <string>          // For using the string class
#include <unordered_map>   // For using hash maps (reviewerID -> count)
#include <vector>          // For dynamic arrays (storing reviewer IDs and texts)
#include <sstream>         // Used indirectly by <iterator> for stream operations (though not directly used here)
#include <iterator>        // Used indirectly by <sstream> (though not directly used here)
#include <cctype>          // For character handling functions like std::isspace
#include <chrono>          // For high-resolution timing
#include "cJSON.h"         // For parsing JSON data from the input file

/**
 * @brief Counts the number of words in a null-terminated C-style string.
 *        Words are separated by whitespace characters.
 * @param text The input C-style string.
 * @return The total number of words found in the string.
 */
int countWordsC(const char *text) {
    int count = 0;       // Initialize word count
    bool inWord = false; // Flag to track if currently inside a word
    // Iterate through the string character by character
    for (const char *p = text; *p; ++p) {
        // Check if the character is not whitespace
        if (!std::isspace(static_cast<unsigned char>(*p))) { // Cast to unsigned char for safety with isspace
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

/**
 * @brief Main function: Reads Amazon reviews, identifies "elaborate" reviews
 *        (>50 words), counts how many such reviews each reviewer wrote,
 *        and outputs reviewers who wrote at least 5 elaborate reviews.
 *        Also prints detailed timing information for different stages.
 */
int main(int argc, char *argv[]) {
    // Start total execution timer
    auto t_start = std::chrono::high_resolution_clock::now();

    // Determine input filename: use default or get from command-line argument
    std::string filename = "Electronics_5.json"; // Default input file
    if (argc > 1) {
        filename = argv[1]; // Use filename provided as the first argument
    }

    // Open the input file
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filename << std::endl;
        return EXIT_FAILURE; // Exit if file cannot be opened
    }

    // Data structures to store review information
    std::unordered_map<std::string, int> elaborateReviewCounts; // Maps reviewerID to their count of elaborate reviews
    std::vector<std::string> reviewersList;  // Stores reviewer IDs in the order they appear
    std::vector<std::string> reviewTexts;    // Stores corresponding review texts in the same order
    std::string line;                        // Buffer to read one line from the file

    // --- Stage 1: Read reviews from file and parse JSON ---
    auto t_read_start = std::chrono::high_resolution_clock::now();
    while (std::getline(file, line)) { // Read file line by line
        if (line.empty()) continue; // Skip empty lines
        // Parse the JSON line using cJSON
        cJSON *json = cJSON_Parse(line.c_str());
        if (!json) continue; // Skip if JSON parsing fails

        // Extract reviewerID and reviewText fields from the JSON object
        cJSON *rid = cJSON_GetObjectItem(json, "reviewerID");
        cJSON *rt = cJSON_GetObjectItem(json, "reviewText");

        // Check if both fields exist and are strings
        if (cJSON_IsString(rid) && cJSON_IsString(rt)) {
            // Store the reviewer ID and review text in parallel vectors
            reviewersList.emplace_back(rid->valuestring);
            reviewTexts.emplace_back(rt->valuestring);
        }

        // Free the memory allocated by cJSON_Parse
        cJSON_Delete(json);
    }
    file.close(); // Close the input file
    auto t_read_end = std::chrono::high_resolution_clock::now();

    int n = reviewTexts.size(); // Total number of reviews read
    // Vector to store flags indicating if a review is elaborate (1) or not (0)
    std::vector<int> isElaborate(n, 0);

    // --- Stage 2: Count words in each review ---
    auto t_count_start = std::chrono::high_resolution_clock::now();
    // Iterate through all review texts
    for (int i = 0; i < n; ++i) {
        // Call countWordsC to count words and check if it exceeds the threshold (50)
        isElaborate[i] = (countWordsC(reviewTexts[i].c_str()) > 50) ? 1 : 0;
    }
    auto t_count_end = std::chrono::high_resolution_clock::now();

    // --- Stage 3: Aggregate elaborate review counts per reviewer ---
    auto t_agg_start = std::chrono::high_resolution_clock::now();
    // Iterate through all reviews
    for (int i = 0; i < n; ++i) {
        // If the review at index i is elaborate
        if (isElaborate[i]) {
            // Increment the count for the corresponding reviewer ID in the map
            // If the reviewerID is not in the map, it's added with a count of 1.
            elaborateReviewCounts[reviewersList[i]]++;
        }
    }
    auto t_agg_end = std::chrono::high_resolution_clock::now();

    // --- Stage 4: Filter reviewers with at least 5 elaborate reviews ---
    auto t_filter_start = std::chrono::high_resolution_clock::now();
    std::vector<std::string> result; // Vector to store the final list of reviewer IDs
    // Iterate through the map of reviewer counts (key-value pairs)
    for (auto const& [reviewerID, count] : elaborateReviewCounts) { // C++17 structured binding
        // Check if the reviewer's elaborate review count meets the threshold (>= 5)
        if (count >= 5) {
            result.push_back(reviewerID); // Add the reviewer ID to the result list
        }
    }
    auto t_filter_end = std::chrono::high_resolution_clock::now();

    // --- Stage 5: Output the result to console and file ---
    auto t_write_start = std::chrono::high_resolution_clock::now();
    std::cout << "Reviewers with at least 5 elaborate reviews:\n";
    // Print the results to the console
    for (const auto &r : result) {
        // Output reviewer ID and their elaborate review count (looked up from the map)
        std::cout << r << " (" << elaborateReviewCounts[r] << ")\n";
    }

    // Open an output file
    std::ofstream out("elaborate_reviewers.txt");
    // Write the results to the file
    for (const auto &r : result) {
        // Output reviewer ID and their elaborate review count, separated by space
        out << r << " " << elaborateReviewCounts[r] << "\n";
    }
    out.close(); // Close the output file
    auto t_write_end = std::chrono::high_resolution_clock::now();

    // Stop the total execution timer
    auto t_end = std::chrono::high_resolution_clock::now();

    // --- Timing Summary ---
    // Lambda function to calculate duration in seconds
    auto to_sec = [](auto start, auto end) {
        return std::chrono::duration<double>(end - start).count();
    };
    // Print timing information for each stage and the total execution time
    std::cout << "\nTiming (seconds):\n";
    std::cout << "  Total:      " << to_sec(t_start, t_end) << "\n";
    std::cout << "  Read:       " << to_sec(t_read_start, t_read_end) << "\n";
    std::cout << "  Count:      " << to_sec(t_count_start, t_count_end) << "\n";
    std::cout << "  Aggregate:  " << to_sec(t_agg_start, t_agg_end) << "\n";
    std::cout << "  Filter:     " << to_sec(t_filter_start, t_filter_end) << "\n";
    std::cout << "  Write:      " << to_sec(t_write_start, t_write_end) << "\n";

    return EXIT_SUCCESS; // Indicate successful execution
}
