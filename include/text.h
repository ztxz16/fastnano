#pragma once
#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>
#include <cstdint>

namespace fastnano {
using View=std::string_view;
int decode64(View encoded,unsigned char *dst,size_t capacity);

// The tokenizer is owned by a worker. All merge nodes, the priority
// queue and the regex stack are provisioned at construction time.
class Tekken {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Tekken(const char *directory,size_t limit);
    ~Tekken();
    View piece(int token) const;
    bool encode(View text,std::vector<int> &out);
    bool chat(View text,View effort,std::vector<int> &out);
};
}
