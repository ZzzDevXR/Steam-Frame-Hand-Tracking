/* SPDX-FileCopyrightText: 2026 ZzzDevXR
 * SPDX-License-Identifier: MIT */
#pragma once
#if defined(__linux__) && defined(__aarch64__)
__asm__(".symver acosf,acosf@GLIBC_2.17");
__asm__(".symver acoshf,acoshf@GLIBC_2.17");
__asm__(".symver asinf,asinf@GLIBC_2.17");
__asm__(".symver atan2f,atan2f@GLIBC_2.17");
__asm__(".symver atanhf,atanhf@GLIBC_2.17");
__asm__(".symver coshf,coshf@GLIBC_2.17");
__asm__(".symver j0f,j0f@GLIBC_2.17");
__asm__(".symver j1f,j1f@GLIBC_2.17");
__asm__(".symver jnf,jnf@GLIBC_2.17");
__asm__(".symver lgammaf,lgammaf@GLIBC_2.17");
__asm__(".symver lgammaf_r,lgammaf_r@GLIBC_2.17");
__asm__(".symver log10f,log10f@GLIBC_2.17");
__asm__(".symver remainder,remainder@GLIBC_2.17");
__asm__(".symver remainderf,remainderf@GLIBC_2.17");
__asm__(".symver sinhf,sinhf@GLIBC_2.17");
__asm__(".symver sqrtf,sqrtf@GLIBC_2.17");
__asm__(".symver tgammaf,tgammaf@GLIBC_2.17");
__asm__(".symver y0f,y0f@GLIBC_2.17");
__asm__(".symver y1f,y1f@GLIBC_2.17");
__asm__(".symver ynf,ynf@GLIBC_2.17");
#endif
