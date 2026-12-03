#include <iostream>

#include "usi/usi_protocol.hpp"

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    shogi::UsiEngine engine(std::cout);
    engine.run_loop(std::cin);
    return 0;
}
