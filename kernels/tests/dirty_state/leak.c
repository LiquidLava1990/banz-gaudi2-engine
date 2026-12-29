// Planted fault of the dirty state check: a kernel that uses what it finds. what: 0 vector local memory, 1 scalar local
// memory, 2 a vector register, 3 nothing (the control of the control). `set` is 0 in every launch, so the compiler has to
// read what lies there. DIRTY_LEAK_CLEAN: the build that sets everything first. DIRTY_LEAK_REGISTER: the build for 2, a
// program of its own, since beside other values the compiler stores one of those for the unset register.
#ifdef DIRTY_LEAK_REGISTER
void main(tensor out, int what, int set) {
  float64 reg;
  v_f32_st_tnsr((int5){0, 0, 0, 0, 0}, out, reg);
}
#else
static __local__ float64 v_left[4];
static __local__ int s_left[4];

void main(tensor out, int what, int set) {
#ifdef DIRTY_LEAK_CLEAN
  set = 1;
#endif
  if (set) {
    v_left[set] = (float64)0.0f;
    s_left[set] = 0;
  }
  float64 x = (float64)0.0f;
  if (what == 0) x = v_left[1];
  if (what == 1) x = (float64)(uint64)(unsigned int)s_left[1];
  v_f32_st_tnsr((int5){0, 0, 0, 0, 0}, out, x);
}
#endif
