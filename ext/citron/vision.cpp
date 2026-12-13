// Image encoding with llama.cpp's mtmd library, on the CPU or on a GPU.
#include <ruby.h>
#include <ruby/thread.h>
extern "C" {
#include "bindings.h"
}
#undef DEPRECATED
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <algorithm>
#include <exception>
#include <string>
#include <vector>

namespace {

const char MARKER[] = "<__media__>";

struct vision {
    llama_model * model;
    mtmd_context * ctx;
};

VALUE vision_class;

void vision_release(vision * v) {
    if (v->ctx) mtmd_free(v->ctx);
    if (v->model) llama_model_free(v->model);
    v->ctx = nullptr;
    v->model = nullptr;
}

void vision_free(void * ptr) {
    vision_release(static_cast<vision *>(ptr));
    xfree(ptr);
}

const rb_data_type_t vision_type = {
    "Citron::Vision::Context", {nullptr, vision_free}, nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY
};

vision * handle(VALUE value) {
    vision * v;
    TypedData_Get_Struct(value, vision, &vision_type, v);
    return v;
}

void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

ggml_backend_dev_t no_devices[] = {nullptr};

ggml_backend_dev_t gpu_device() {
    ggml_backend_dev_t device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return device ? device : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
}

// Whether this build can encode images on a GPU.
VALUE vision_gpu(VALUE) {
    return gpu_device() ? Qtrue : Qfalse;
}

VALUE vision_open(VALUE, VALUE projector, VALUE model, VALUE threads, VALUE gpu) {
    vision * v;
    VALUE result = TypedData_Make_Struct(vision_class, vision, &vision_type, v);
    v->model = nullptr;
    v->ctx = nullptr;
    const char * projector_path = StringValueCStr(projector);
    const char * model_path = StringValueCStr(model);
    int n_threads = NUM2INT(threads);
    bool use_gpu = RTEST(gpu);
    const char * error = nullptr;
    try {
        // The library reads the tokenizer and the position scheme from the
        // text model; its weights are not needed.
        llama_model_params model_params = llama_model_default_params();
        model_params.vocab_only = true;
        model_params.devices = no_devices;
        v->model = llama_model_load_from_file(model_path, model_params);
        ggml_backend_dev_t device = use_gpu ? gpu_device() : nullptr;
        if (use_gpu && !device) {
            error = "no GPU is available to the vision encoder";
        } else if (v->model) {
            mtmd_helper_log_set(quiet_log, nullptr);
            mtmd_context_params params = mtmd_context_params_default();
            params.use_gpu = use_gpu;
            params.device = device;
            params.print_timings = false;
            // On a GPU, encode a largest image once: the encoder then holds
            // all the device memory it will ever use before Citron measures
            // what is left for the model.
            params.warmup = use_gpu;
            params.n_threads = n_threads;
            params.media_marker = MARKER;
            v->ctx = mtmd_init_from_file(projector_path, v->model, params);
            if (!v->ctx) error = "could not load the vision projector";
            else if (!mtmd_support_vision(v->ctx)) error = "the projector has no vision encoder";
            else if (!mtmd_decode_use_mrope(v->ctx)) error = "expected a projector with two-dimensional positions";
        } else {
            error = "could not open the vocabulary for the vision encoder";
        }
    } catch (const std::exception &) {
        error = "could not load the vision projector";
    }
    if (error) {
        vision_release(v);
        rb_raise(rb_eIOError, "%s", error);
    }
    return result;
}

VALUE vision_close(VALUE, VALUE value) {
    vision_release(handle(value));
    return Qnil;
}

struct encode_job {
    mtmd_context * ctx;
    std::vector<unsigned char> data;
    size_t dim;
    std::vector<float> embeddings;
    std::vector<llama_token> before, after;
    int nx = 0, ny = 0, n_pos = 0;
    std::string error;
};

void encode_image(encode_job * job, const mtmd_input_chunk * chunk) {
    const mtmd_image_tokens * tokens = mtmd_input_chunk_get_tokens_image(chunk);
    size_t n = mtmd_image_tokens_get_n_tokens(tokens);
    for (size_t i = 0; i < n; ++i) {
        mtmd_decoder_pos pos = mtmd_image_tokens_get_decoder_pos(tokens, 0, i);
        job->nx = std::max(job->nx, (int) pos.x + 1);
        job->ny = std::max(job->ny, (int) pos.y + 1);
    }
    // Citron lays the patches out row by row from these two counts.
    bool grid = n > 0 && (size_t) job->nx * job->ny == n;
    for (size_t i = 0; grid && i < n; ++i) {
        mtmd_decoder_pos pos = mtmd_image_tokens_get_decoder_pos(tokens, 0, i);
        grid = pos.t == 0 && pos.x == (llama_pos) (i % job->nx) && pos.y == (llama_pos) (i / job->nx);
    }
    if (!grid) {
        job->error = "unsupported image token layout";
        return;
    }
    job->n_pos = mtmd_image_tokens_get_n_pos(tokens);
    if (mtmd_encode_chunk(job->ctx, chunk) != 0) {
        job->error = "could not encode the image";
        return;
    }
    const float * output = mtmd_get_output_embd(job->ctx);
    job->embeddings.assign(output, output + n * job->dim);
}

void * encode_run(void * arg) {
    encode_job * job = static_cast<encode_job *>(arg);
    mtmd_bitmap * bitmap = nullptr;
    mtmd_input_chunks * chunks = nullptr;
    try {
        mtmd_helper_bitmap_wrapper wrapper = mtmd_helper_bitmap_init_from_buf(
            job->ctx, job->data.data(), job->data.size(), false, mtmd_helper_init_opt_default());
        bitmap = wrapper.bitmap;
        if (!bitmap || wrapper.video_ctx) {
            job->error = "unsupported image format";
        } else {
            chunks = mtmd_input_chunks_init();
            mtmd_input_text text = { MARKER, sizeof(MARKER) - 1, false, true };
            const mtmd_bitmap * bitmaps[1] = { bitmap };
            if (mtmd_tokenize(job->ctx, chunks, &text, bitmaps, 1) != 0) job->error = "could not prepare the image";
            bool seen = false;
            for (size_t i = 0; job->error.empty() && i < mtmd_input_chunks_size(chunks); ++i) {
                const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
                switch (mtmd_input_chunk_get_type(chunk)) {
                case MTMD_INPUT_CHUNK_TYPE_TEXT: {
                    size_t n;
                    const llama_token * ids = mtmd_input_chunk_get_tokens_text(chunk, &n);
                    std::vector<llama_token> & side = seen ? job->after : job->before;
                    side.insert(side.end(), ids, ids + n);
                    break;
                }
                case MTMD_INPUT_CHUNK_TYPE_IMAGE:
                    if (seen) job->error = "expected a single image";
                    else encode_image(job, chunk);
                    seen = true;
                    break;
                default:
                    job->error = "expected an image";
                }
            }
            if (job->error.empty() && !seen) job->error = "expected an image";
        }
    } catch (const std::exception & e) {
        job->error = e.what();
    }
    if (chunks) mtmd_input_chunks_free(chunks);
    if (bitmap) mtmd_bitmap_free(bitmap);
    return nullptr;
}

// [embeddings, columns, rows, positions, tokens before, tokens after]
VALUE vision_encode(VALUE, VALUE value, VALUE bytes, VALUE dim) {
    vision * v = handle(value);
    if (!v->ctx) rb_raise(rb_eIOError, "vision encoder is closed");
    StringValue(bytes);
    encode_job * job = new encode_job();
    job->ctx = v->ctx;
    job->dim = NUM2SIZET(dim);
    job->data.assign((const unsigned char *) RSTRING_PTR(bytes), (const unsigned char *) RSTRING_PTR(bytes) + RSTRING_LEN(bytes));
    rb_thread_call_without_gvl(encode_run, job, nullptr, nullptr);
    VALUE result = Qnil;
    VALUE message = Qnil;
    if (job->error.empty()) {
        VALUE before = rb_ary_new(), after = rb_ary_new();
        for (llama_token id : job->before) rb_ary_push(before, INT2NUM(id));
        for (llama_token id : job->after) rb_ary_push(after, INT2NUM(id));
        VALUE embeddings = rb_str_new((const char *) job->embeddings.data(), job->embeddings.size() * sizeof(float));
        result = rb_ary_new_from_args(6, embeddings, INT2NUM(job->nx), INT2NUM(job->ny), INT2NUM(job->n_pos), before, after);
    } else {
        message = rb_str_new_cstr(job->error.c_str());
    }
    delete job;
    if (!NIL_P(message)) rb_raise(rb_eArgError, "%s", StringValueCStr(message));
    return result;
}

} // namespace

extern "C" void citron_init_vision(VALUE citron) {
    vision_class = rb_define_class_under(citron, "VisionContext", rb_cObject);
    rb_undef_alloc_func(vision_class);
    VALUE native = rb_define_module_under(citron, "VisionNative");
    rb_define_singleton_method(native, "open", RUBY_METHOD_FUNC(vision_open), 4);
    rb_define_singleton_method(native, "gpu?", RUBY_METHOD_FUNC(vision_gpu), 0);
    rb_define_singleton_method(native, "close", RUBY_METHOD_FUNC(vision_close), 1);
    rb_define_singleton_method(native, "encode", RUBY_METHOD_FUNC(vision_encode), 3);
}
