#pragma once

#define BOOST_MP_STANDALONE 1

#ifndef MX_COL_MAJOR
#define MX_COL_MAJOR 1
#endif

#ifndef MX_RIGHT_HANDED
#define MX_RIGHT_HANDED 1
#endif

#ifndef MX_USE_INTRINSIC_ZYX
#define MX_USE_INTRINSIC_ZYX 1
#endif

#ifndef MX_ALIGN16
#define MX_ALIGN16 0
#endif

#ifndef MX_STRICT_UNION
#define MX_STRICT_UNION 0
#endif

#ifndef MX_CLIP_D3D
#define MX_CLIP_D3D 0
#endif

#ifndef MX_FAST_MATH
#define MX_FAST_MATH 0
#endif

#ifndef MX_NO_EXCEPTIONS
#define MX_NO_EXCEPTIONS 1
#endif

#if defined(__SIZEOF_INT128__)
#define MX_HAS_INT128 1
#else
#define MX_HAS_INT128 0
#endif

