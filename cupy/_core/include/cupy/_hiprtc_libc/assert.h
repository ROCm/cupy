/* Device-side assert for hiprtc when no C library headers are installed.
   Same expansion as glibc: the failure handler is HIP's __assert_fail. */
#undef assert
#ifdef NDEBUG
#define assert(e) ((void)0)
#else
#define assert(e) (static_cast<bool>(e) ? void(0) : __assert_fail(#e, __FILE__, __LINE__, __PRETTY_FUNCTION__))
#endif
