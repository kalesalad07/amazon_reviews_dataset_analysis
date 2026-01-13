TARGET = parta partb partd parte partf partg parth

parta: cuda_toprated.cu cJSON.c
	nvcc -o parta cuda_toprated.cu cJSON.c
	./parta

partb: cuda_toprated_optimized.cu cJSON.c
	nvcc -o partb cuda_toprated_optimized.cu cJSON.c
	./partb

partd: sentiment_score.cu cJSON.c
	nvcc -o partd sentiment_score.cu cJSON.c
	./partd

parte: ss_opt.cu cJSON.c 
	nvcc ss_opt.cu cJSON.c -o parte -std=c++11 -O3 -arch=sm_50
	./parte

partg: c_elaborate.cpp cJSON.c 
	g++ -std=c++17 -o partg c_elaborate.cpp cJSON.c 
	./partg

parth: 
	g++ -std=c++17 -o parth c_elaborate_openmp.cpp cJSON.c -fopenmp
	./parth

clean:
	rm -f $(TARGET)