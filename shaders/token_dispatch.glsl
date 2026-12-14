// Stateful workgroups advance their own convolution or delta state in order.
// Independent operations use one dispatch dimension for prompt positions.
void main() {
#ifdef PROMPT
    token = gl_WorkGroupID.y;
    if (schedule.serial_tokens > 0) {
        for (token = 0; token < schedule.serial_tokens; ++token) {
#ifdef STRIDED
            select_token();
#endif
#ifdef CHECK_PROMPT_POSITION
            // A padded batch repeats its final position. Its rows of padding
            // must not advance any state, and most serial operations stop
            // at the first of them. The PLE convolution feeds every later
            // kernel of its row, so it goes on, with its history as the
            // last real row left it.
            if(token>0 && w[p.o]==w[p.o-1]) {
#ifdef QWEN4
                if(p.op!=28) break;
                padding=true;
#else
                break;
#endif
            }
#endif
            execute_token();
            memoryBarrierBuffer();
            barrier();
        }
        return;
    }
#ifdef STRIDED
    select_token();
#endif
#endif
    execute_token();
}
