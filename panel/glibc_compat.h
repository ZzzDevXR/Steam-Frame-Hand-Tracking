#pragma once
#if defined(__linux__) && defined(__aarch64__)
__asm__(".symver atan2f,atan2f@GLIBC_2.17");
__asm__(".symver sqrtf,sqrtf@GLIBC_2.17");
#endif
