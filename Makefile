
CXX = g++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -fopenmp -march=native
TARGET = matmul_bench
SRC = src/main.cpp

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET) results.csv
