#include <iostream>
#include "version.hpp"

int main() {
    std::cout << shogi::kEngineName << " " << shogi::kEngineVersion << "\n";
    return 0;
}
