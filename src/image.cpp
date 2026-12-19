#include "vision.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <cstddef>

namespace {
// Fixed image decoder storage. stb_image requests are served from a
// resettable buffer and never escape the synchronous image upload.
struct Pool {
    std::unique_ptr<unsigned char[]> bytes;
    size_t used=0;
    static constexpr size_t size=192ull<<20;
    void *take(size_t n) {
        if(n>size-used || n+32>size-used) return nullptr;
        auto p=bytes.get()+used;
        used+=(n+31)&~size_t(15);
        memcpy(p,&n,sizeof(n));
        return p+16;
    }
    void *grow(void *p,size_t n) {
        auto d=take(n);
        if(p && d) {
            size_t m;
            memcpy(&m,static_cast<unsigned char *>(p)-16,sizeof(m));
            memcpy(d,p,std::min(n,m));
        }
        return d;
    }
};
thread_local Pool imagePool;
}
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_MAX_DIMENSIONS 8192
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_MALLOC(n) imagePool.take(n)
#define STBI_REALLOC(p,n) imagePool.grow(p,n)
#define STBI_FREE(p) ((void)0)
#include <stb/stb_image.h>

namespace fastnano {
bool decodeImage(View url,Raster &image) {
    if(!imagePool.bytes) {
        if(sealed()) return false;
        imagePool.bytes.reset(new unsigned char[Pool::size]);
    }
    imagePool.used=0;
    auto sep=url.find(";base64,");
    if(!url.starts_with("data:image/") || sep==View::npos) return false;
    url.remove_prefix(sep+8);
    if(url.empty() || url.size()>(16u<<20)) return false;
    auto bytes=static_cast<unsigned char *>(imagePool.take(url.size()));
    if(!bytes) return false;
    int n=decode64(url,bytes,url.size()),ch=0;
    if(n<=0 || !stbi_info_from_memory(bytes,n,&image.width,&image.height,&ch) ||
       image.width<=0 || image.height<=0 || int64_t(image.width)*image.height>16000000) return false;
    image.rgba=stbi_load_from_memory(bytes,n,&image.width,&image.height,&ch,4);
    return image.rgba!=nullptr;
}
}
