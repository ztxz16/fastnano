#pragma once
#include "fastnano.h"
#include "text.h"
namespace fastnano {
struct Vision;
// Features are staged in token order on the primary device. Each request
// starts at row zero and consumes them synchronously during prefill.
Vision *loadVision(const Config &);
void freeVision(Vision *);
const void *features(Vision *);
int encodeImage(Vision *,View dataUrl,int offset,int &width,int &height);
struct Raster {
    int width,height;
    const unsigned char *rgba;
};
bool decodeImage(View url,Raster &image);
}
