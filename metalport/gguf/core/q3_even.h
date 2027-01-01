// q3.even: see q3_even.mm
#pragma once
#include "core.h"
namespace core {
// Does this chip's matrix unit give its lanes the numbers that q3.even puts there? Asked once, by a small kernel. A way that needs q3.even has to ask it.
bool lanes_fit_even(const Chip & chip);
}
