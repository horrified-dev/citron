#ifndef COOP_LAYOUT_GLSL
#define COOP_LAYOUT_GLSL
// How the driver spreads a 16x16 cooperative matrix over a wave32 subgroup.
// Lane n always owns row n%16 of A and column n%16 of B and of the
// accumulator. The other index follows the board's WMMA register format:
//   0, gfx11 (RX 7900 XTX): A and B keep all sixteen K elements in every
//      lane, both half-waves alike. Accumulator element e is row 2*e+n/16.
//   1, gfx12 (RX 9060 XT): a lane keeps eight elements of each matrix:
//      K, or the accumulator row, e+8*(n/16).
// The host sets the board's layout when it creates each pipeline.
layout(constant_id=4) const uint coop_layout=0;
// Elements of A or B in a lane, and the K index of its element i.
#define COOP_K (coop_layout==0 ? 16u : 8u)
#define COOP_K_AT(i,lane) (coop_layout==0 ? (i) : (i)+8u*((lane)/16u))
// The accumulator row of a lane's element e.
#define COOP_ROW(e,lane) (coop_layout==0 ? 2u*(e)+(lane)/16u : (e)+8u*((lane)/16u))
// Elements of a lane that can fall in accumulator rows 0 to 7, and whether
// element e does (a matrix of eight rows leaves the other eight unused).
#define COOP_LOW_ROWS (coop_layout==0 ? 4u : 8u)
#define COOP_ROW_LOW(e,lane) (coop_layout==0 || (lane)<16u)
#endif
