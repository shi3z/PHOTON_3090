#include "gguf.h"
#include "ggml-backend.h"
#include "llama.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <regex>
#include <thread>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

using json = nlohmann::json;
namespace fs = std::filesystem;

static constexpr const char * format = "inkling2-photon-verified-v4";
static constexpr const char * hiergen_format = "inkling2-photon-hiergen-v5";
static constexpr const char * portable_format = "photon-hiergen-portable-v1";
static constexpr const char * retrofit_format = "inkling2-photon-retrofit-v1";
static constexpr const char * retrofit_pooling_format = "inkling2-photon-retrofit-v2";
static constexpr const char * retrofit_split_pooling_format = "inkling2-photon-retrofit-v3";
static constexpr const char * reuse_format = "inkling2-photon-reuse-v3";
static constexpr const char * previous_format = "inkling2-photon-reuse-v2";
static constexpr int draft_tokens = 16;

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static int argument(const char * value, int min, int max) {
    size_t consumed = 0;
    const int number = std::stoi(value, &consumed);
    require(value[consumed] == '\0' && number >= min && number <= max,
            "integer argument outside the supported range");
    return number;
}

// Read only the GGUF directory. Each embedding row is read on demand from the
// same file that supplies the original quantized MoE and attention tensors.
class Weights {
public:
    explicit Weights(const fs::path & path, bool portable = false)
        : path(fs::canonical(path)), file(this->path, std::ios::binary) {
        require(bool(file), "could not open GGUF");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(this->path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(header), "could not read GGUF metadata");
        const auto arch_key = gguf_find_key(header.get(), "general.architecture");
        require(arch_key >= 0 && gguf_get_kv_type(header.get(), arch_key) == GGUF_TYPE_STRING,
                "missing GGUF architecture");
        const std::string architecture = gguf_get_val_str(header.get(), arch_key);
        inkling_input = architecture == "inkling2_loop";
        require(portable || inkling_input,
                "this runtime expects the Unlock GGUF in inkling2_loop layout");
        const auto index = gguf_find_tensor(header.get(), "token_embd.weight");
        require(index >= 0, "GGUF has no token embedding");
        token_conditioned = gguf_find_tensor(header.get(), "per_layer_token_embd.weight") >= 0;
        const auto * shape = gguf_get_tensor_ne(header.get(), index);
        require(shape[0] > 0 && shape[0] <= 16384 && shape[1] > 0 &&
                    shape[2] == 1 && shape[3] == 1, "unsupported token embedding shape");
        if (inkling_input) {
            require(shape[0] == 2304 && shape[1] >= 200058,
                    "unexpected Inkling 2 Mini token embedding shape");
        }
        width = static_cast<int>(shape[0]);
        rows = shape[1];
        embedding_type = gguf_get_tensor_type(header.get(), index);
        offset = gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), index);
        row_bytes = ggml_row_size(embedding_type, width);
        const auto file_size = fs::file_size(this->path);
        require(offset <= file_size && static_cast<uint64_t>(rows) <= (file_size - offset) / row_bytes,
                "embedding rows extend beyond GGUF");
        for (int layer = 0; inkling_input && layer < 24; ++layer) {
            const std::string prefix = "blk." + std::to_string(layer) + ".";
            for (const char * name : {"ffn_gate_inp.weight", "ffn_gate_up_exps.weight",
                                      "ffn_down_exps.weight"}) {
                const auto tensor = gguf_find_tensor(header.get(), (prefix + name).c_str());
                require(tensor >= 0, "missing learned MoE tensor");
                const auto * moeshape = gguf_get_tensor_ne(header.get(), tensor);
                const bool router = std::strcmp(name, "ffn_gate_inp.weight") == 0;
                require((router ? moeshape[1] : moeshape[2]) == 128,
                        "unexpected Inkling 2 Mini MoE shape");
            }
        }
        identity = {{"path", this->path.u8string()}, {"bytes", file_size},
                    {"architecture", architecture}, {"width", width},
                    {"tensor_count", gguf_get_n_tensors(header.get())},
                    {"embedding_type", ggml_type_name(embedding_type)},
                    {"embedding_offset", offset}, {"embedding_rows", rows}};
#ifndef _WIN32
        // read-only map of the embedding rows: lookups need no file position, so threads can share them
        const int fd = ::open(this->path.c_str(), O_RDONLY);
        if (fd >= 0) {
            void * data = ::mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
            ::close(fd);
            if (data != MAP_FAILED) {
                mapped = static_cast<const char *>(data);
                mapped_size = file_size;
            }
        }
#endif
    }

    ~Weights() {
#ifndef _WIN32
        if (mapped) {
            ::munmap(const_cast<char *>(mapped), mapped_size);
        }
#endif
    }

    Weights(const Weights &) = delete;
    Weights & operator=(const Weights &) = delete;


    std::vector<float> embedding(llama_token token) {
        require(token >= 0 && token < rows, "token outside the GGUF embedding table");
        if (mapped) {
            const char * encoded = mapped + offset + row_bytes * token;
            std::vector<float> result(width);
            if (embedding_type == GGML_TYPE_F32) {
                std::memcpy(result.data(), encoded, row_bytes);
            } else {
                const auto convert = ggml_get_type_traits(embedding_type)->to_float;
                require(convert != nullptr, "unsupported token embedding quantization");
                convert(encoded, result.data(), width);
            }
            return result;
        }
        file.seekg(offset + row_bytes * token);
        std::vector<char> encoded(row_bytes);
        require(bool(file.read(encoded.data(), encoded.size())), "could not read token embedding");
        std::vector<float> result(width);
        if (embedding_type == GGML_TYPE_F32) {
            std::memcpy(result.data(), encoded.data(), row_bytes);
        } else {
            const auto convert = ggml_get_type_traits(embedding_type)->to_float;
            require(convert != nullptr, "unsupported token embedding quantization");
            convert(encoded.data(), result.data(), width);
        }
        return result;
    }

    // Load the normalization once. After this, normalized_embedding() is safe to call from several threads
    // when the file is mapped.
    bool prepare_parallel() {
        if (inkling_input) {
            load_embedding_norm();
        }
        return mapped != nullptr;
    }

    std::vector<float> normalized_embedding(llama_token token) {
        if (!inkling_input) return embedding(token);
        load_embedding_norm();
        auto row = embedding(token);
        const double squared = std::inner_product(row.begin(), row.end(), row.begin(), 0.0);
        const auto inverse_rms = 1.0f / std::sqrt(static_cast<float>(squared / width) + embedding_epsilon);
        for (int column = 0; column < width; ++column) {
            row[column] = row[column] * inverse_rms * embedding_norm[column];
        }
        return row;
    }

    fs::path path;
    int width = 0;
    bool token_conditioned = false;
    json identity;

private:
    void load_embedding_norm() {
        if (embedding_norm.empty()) {
            std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
                gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
            require(bool(header), "could not read token normalization metadata");
            const auto norm = gguf_find_tensor(header.get(), "token_embd_norm.weight");
            const auto eps = gguf_find_key(header.get(), "inkling2_loop.attention.layer_norm_rms_epsilon");
            require(norm >= 0 && gguf_get_tensor_ne(header.get(), norm)[0] == width &&
                        gguf_get_tensor_ne(header.get(), norm)[1] == 1 &&
                        eps >= 0 && gguf_get_kv_type(header.get(), eps) == GGUF_TYPE_FLOAT32,
                    "invalid source token normalization");
            const auto type = gguf_get_tensor_type(header.get(), norm);
            std::vector<char> data(ggml_row_size(type, width));
            file.seekg(gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), norm));
            require(bool(file.read(data.data(), data.size())), "could not read source token normalization");
            embedding_norm.resize(width);
            if (type == GGML_TYPE_F32) {
                std::memcpy(embedding_norm.data(), data.data(), data.size());
            } else {
                const auto convert = ggml_get_type_traits(type)->to_float;
                require(convert != nullptr, "unsupported source token normalization type");
                convert(data.data(), embedding_norm.data(), width);
            }
            embedding_epsilon = gguf_get_val_f32(header.get(), eps);
            require(std::isfinite(embedding_epsilon) && embedding_epsilon > 0,
                    "invalid source token normalization epsilon");
        }
    }

    bool inkling_input = false;
    const char * mapped = nullptr;
    size_t mapped_size = 0;
    std::ifstream file;
    std::vector<float> embedding_norm;
    float embedding_epsilon = 0.0f;
    int64_t rows = 0;
    size_t offset = 0;
    size_t row_bytes = 0;
    ggml_type embedding_type{};
};

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;

static Model load_model(const fs::path & path, bool cuda, int gpu_layers = -1) {
    auto params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    if (cuda) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            const auto device = ggml_backend_dev_get(i);
            if (std::string(ggml_backend_dev_name(device)).rfind("CUDA", 0) == 0) {
                devices[0] = device;
                break;
            }
        }
        require(devices[0] && llama_supports_gpu_offload(), "PHOTON requires a visible CUDA GPU");
    }
    params.devices = devices;
    params.n_gpu_layers = cuda ? gpu_layers : 0;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    params.use_extra_bufts = false;
    Model model(llama_model_load_from_file(path.u8string().c_str(), params), llama_model_free);
    require(bool(model), "llama.cpp could not load the original Unlock model");
    return model;
}

// The same index as std::max_element, which skips NaN except a NaN first element.
// Eight running maxima, so the compiler can vectorize the scan.
static const float * first_max(const float * begin, const float * end) {
    const size_t n = end - begin;
    if (n == 0 || begin[0] != begin[0]) {
        return begin;
    }
    float m[8] = {begin[0], begin[0], begin[0], begin[0], begin[0], begin[0], begin[0], begin[0]};
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int j = 0; j < 8; ++j) {
            m[j] = begin[i + j] > m[j] ? begin[i + j] : m[j];
        }
    }
    for (; i < n; ++i) {
        m[0] = begin[i] > m[0] ? begin[i] : m[0];
    }
    float best = m[0];
    for (int j = 1; j < 8; ++j) {
        best = m[j] > best ? m[j] : best;
    }
    return std::find(begin, end, best);
}

class Session {
public:
    Session(llama_model * model, int limit, int threads, bool embeddings = true, int rollback = 0,
            bool compact_kv = false, ggml_backend_sched_eval_callback callback = nullptr, void * callback_data = nullptr)
        : ctx(nullptr, llama_free), batch(nullptr, llama_batch_ext_free) {
        width = llama_model_n_embd_inp(model);
        use_projected_hidden = embeddings && llama_model_n_embd_out(model) != width;
        capture_projected_hidden = use_projected_hidden;
        auto params = llama_context_default_params();
        params.n_ctx = limit;
        params.n_batch = std::min(limit, 256);
        params.n_ubatch = params.n_batch;
        params.n_threads = params.n_threads_batch = threads;
        params.n_rs_seq = rollback;
        if (compact_kv) {
            params.type_k = GGML_TYPE_Q8_0;
            params.type_v = GGML_TYPE_Q8_0;
        }
        params.embeddings = embeddings && !use_projected_hidden;
        params.pooling_type = LLAMA_POOLING_TYPE_NONE;
        require(!use_projected_hidden || !callback, "projected hidden extraction already uses the backend callback");
        params.cb_eval = use_projected_hidden ? read_projected_hidden : callback;
        params.cb_eval_user_data = use_projected_hidden ? this : callback_data;
        ctx.reset(llama_init_from_model(model, params));
        require(bool(ctx) && llama_n_ctx(ctx.get()) >= static_cast<unsigned>(limit),
                "could not allocate Inkling context");
        batch.reset(llama_batch_ext_init(ctx.get()));
        require(bool(batch), "could not allocate Inkling batch");
        batch_size = params.n_batch;
    }

    void reset() {
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        position = 0;
    }

    void synchronize() {
        llama_synchronize(ctx.get());
    }

    json state_footprint() const {
        return {{"positions", position}, {"capacity_positions", llama_n_ctx(ctx.get())},
                {"serialized_sequence_bytes", llama_state_seq_get_size(ctx.get(), 0)}};
    }

    void step(llama_token token) {
        append(&token, 1);
    }

    void append(const llama_token * tokens, int count) {
        for (int start = 0; start < count; start += batch_size) {
            llama_batch_ext_clear(batch.get());
            const int length = std::min(batch_size, count - start);
            for (int i = 0; i < length; ++i) {
                attach(llama_batch_ext_add_token(batch.get(), 0, tokens[start + i]));
            }
            evaluate(length - 1);
        }
    }

    void append_draft(const llama_token * tokens, int count) {
        require(count > 0 && count <= batch_size, "invalid draft batch size");
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < count; ++i) {
            attach(llama_batch_ext_add_token(batch.get(), 0, tokens[i]));
            require(llama_batch_ext_set_output_logits(batch.get(), i, true), "could not request draft logits");
        }
        evaluate(count - 1);
    }

    json teacher_rows(const std::vector<llama_token> & tokens, const std::vector<int> & positions,
                      int vocabulary, std::vector<float> & normalized) {
        json rows = json::array();
        size_t next = 0;
        for (int start = 0; start < static_cast<int>(tokens.size()) && next < positions.size();
             start += batch_size) {
            llama_batch_ext_clear(batch.get());
            const int length = std::min(batch_size, static_cast<int>(tokens.size()) - start);
            const size_t first = next;
            for (int i = 0; i < length; ++i) {
                attach(llama_batch_ext_add_token(batch.get(), 0, tokens[start + i]));
                if (next < positions.size() && positions[next] == start + i + 1) {
                    require(llama_batch_ext_set_output_logits(batch.get(), i, true),
                            "could not request teacher logits");
                    ++next;
                }
            }
            normalized.clear();
            evaluate(length - 1);
            const size_t output_rows = next - first + (next == first || positions[next - 1] != start + length);
            require(normalized.size() == output_rows * width, "unexpected native teacher state shape");
            for (size_t row = first; row < next; ++row) {
                const int offset = positions[row] - start - 1;
                const float * scores = llama_get_logits_ith(ctx.get(), offset);
                const float * hidden = normalized.data() + (row - first) * width;
                require(scores, "missing native teacher logits");
                rows.push_back({{"position", positions[row]},
                                {"logits", std::vector<float>(scores, scores + vocabulary)},
                                {"hidden", std::vector<float>(hidden, hidden + width)}});
            }
        }
        return rows;
    }

    bool discard_after(llama_pos first_rejected) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, first_rejected, -1)) {
            return false;
        }
        position = first_rejected;
        return true;
    }

    void step(const std::vector<float> & state) {
        require(static_cast<int>(state.size()) == width, "latent width mismatch");
        llama_batch_ext_clear(batch.get());
        const llama_embd embedding{state.data(), 1, state.size()};
        attach(llama_batch_ext_add_embd(batch.get(), 0, embedding));
        evaluate(0);
    }

    void append_latents(const std::vector<std::vector<float>> & states) {
        require(!states.empty(), "empty latent batch");
        for (size_t begin = 0; begin < states.size(); begin += batch_size) {
            const size_t end = std::min(states.size(), begin + batch_size);
            llama_batch_ext_clear(batch.get());
            for (size_t index = begin; index < end; ++index) {
                const auto & row = states[index];
                require(static_cast<int>(row.size()) == width, "latent width mismatch");
                attach(llama_batch_ext_add_embd(batch.get(), 0, {row.data(), 1, row.size()}));
            }
            evaluate(static_cast<int>(end - begin - 1));
        }
    }

    void prefill_latents(const std::vector<std::vector<float>> & states, bool final_batch, bool return_hidden = true) {
        const int count = static_cast<int>(states.size());
        require(count > 0, "empty latent prefill batch");
        const int intermediate = count - static_cast<int>(final_batch);
        capture_projected_hidden = false;
        llama_set_embeddings(ctx.get(), false);
        for (int start = 0; start < intermediate; start += batch_size) {
            llama_batch_ext_clear(batch.get());
            const int length = std::min(batch_size, intermediate - start);
            for (int i = 0; i < length; ++i) {
                const auto & state = states[start + i];
                require(static_cast<int>(state.size()) == width, "latent width mismatch");
                attach(llama_batch_ext_add_embd(batch.get(), 0, {state.data(), 1, state.size()}));
            }
            evaluate(length - 1);
        }
        capture_projected_hidden = use_projected_hidden && return_hidden;
        llama_set_embeddings(ctx.get(), return_hidden && !use_projected_hidden);
        if (final_batch) {
            step(states.back());
        }
    }

    std::vector<float> hidden() {
        if (use_projected_hidden) {
            require(projected_hidden.size() == static_cast<size_t>(width),
                    "backend did not expose a projected hidden state in the input embedding width");
            return projected_hidden;
        }
        const float * state = llama_get_embeddings_ith(ctx.get(), -1);
        require(state != nullptr, "runtime did not return a token hidden state");
        return {state, state + width};
    }

    std::vector<float> logits(int vocabulary) {
        const float * state = llama_get_logits_ith(ctx.get(), -1);
        require(state != nullptr, "runtime did not return token logits");
        return {state, state + vocabulary};
    }

    llama_token sample(llama_sampler * sampler, int vocabulary, const std::vector<llama_token> & allowed,
                       int output_index = -1) {
        float * logits = llama_get_logits_ith(ctx.get(), output_index);
        require(logits != nullptr, "runtime did not return logits");
        if (!allowed.empty()) {
            std::vector<float> scores;
            scores.reserve(allowed.size());
            for (const auto token : allowed) {
                scores.push_back(logits[token]);
            }
            std::fill(logits, logits + vocabulary, -std::numeric_limits<float>::infinity());
            for (size_t i = 0; i < allowed.size(); ++i) {
                logits[allowed[i]] = scores[i];
            }
        }
        if (sampler) {
            return llama_sampler_sample(sampler, ctx.get(), output_index);
        }
        const auto * best = first_max(logits, logits + vocabulary);
        require(std::isfinite(*best), "model returned a non-finite logit");
        return static_cast<llama_token>(best - logits);
    }

    llama_pos position = 0;

private:
    static bool read_projected_hidden(ggml_tensor * tensor, bool ask, void * data) {
        auto & session = *static_cast<Session *>(data);
        const bool selected = session.capture_projected_hidden &&
            std::strcmp(ggml_get_name(tensor), "result_norm") == 0 &&
            tensor->type == GGML_TYPE_F32 && tensor->ne[0] == session.width &&
            tensor->ne[1] > 0 && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
            tensor->nb[0] == sizeof(float);
        if (ask) return selected;
        if (selected) {
            session.projected_hidden.resize(session.width);
            ggml_backend_tensor_get(tensor, session.projected_hidden.data(),
                                    (tensor->ne[1] - 1) * tensor->nb[1],
                                    session.width * sizeof(float));
        }
        return true;
    }

    void attach(int index) {
        require(index >= 0 && llama_batch_ext_set_pos(batch.get(), index, &position),
                "could not append input to the Inkling batch");
        ++position;
    }

    void evaluate(int last) {
        if (capture_projected_hidden) projected_hidden.clear();
        require(llama_batch_ext_set_output_logits(batch.get(), last, true) &&
                    llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                "Inkling evaluation failed");
    }

    std::unique_ptr<llama_context, decltype(&llama_free)> ctx;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch;
    int width = 0;
    int batch_size = 0;
    bool use_projected_hidden = false;
    bool capture_projected_hidden = false;
    std::vector<float> projected_hidden;
};

static float rms(const std::vector<float> & values) {
    double squares = 0;
    for (float value : values) {
        squares += double(value) * value;
    }
    return static_cast<float>(std::sqrt(squares / values.size()));
}

static std::vector<float> at_scale(std::vector<float> values, float scale) {
    const float magnitude = rms(values);
    require(std::isfinite(magnitude) && magnitude > 0, "invalid latent RMS");
    for (float & value : values) {
        value *= scale / magnitude;
    }
    return values;
}

static std::vector<float> chunk_summary(const std::vector<std::vector<float>> & rows, float scale) {
    require(!rows.empty(), "cannot compress an empty chunk");
    std::vector<float> mean(rows.front().size());
    for (const auto & row : rows) {
        for (size_t i = 0; i < mean.size(); ++i) {
            mean[i] += row[i] / static_cast<float>(rows.size());
        }
    }
    return at_scale(std::move(mean), scale);
}

static std::string detokenize(const llama_vocab * vocab, const std::vector<llama_token> & tokens,
                              bool special = false) {
    if (tokens.empty()) {
        return {};
    }
    const auto size = -llama_detokenize(vocab, tokens.data(), tokens.size(), nullptr, 0, true, special);
    if (size == 0) {
        return {};
    }
    require(size > 0, "could not size the decoded text");
    std::string output(size, '\0');
    require(llama_detokenize(vocab, tokens.data(), tokens.size(), output.data(), size, true, special)
                == size, "could not detokenize generation");
    return output;
}

// A compact side channel for information that pooling into a latent can erase.
// Keep only query-term IDs per input position, and copy a bounded span of
// original token IDs back into the decoder when it has left the exact window.
class PromptRecall {
public:
    PromptRecall(const llama_vocab * vocab, const std::vector<llama_token> & prompt, int limit)
        : vocab(vocab), prompt(prompt), limit(limit) {
        if (limit == 0) {
            return;
        }
        // Freeze the lookup query at prefill. Model-generated tokens must not
        // change which old spans are relevant to the input question.
        constexpr int query_window = 32;
        const int query_lower = std::max(0, int(prompt.size()) - query_window);
        int query_start = query_lower;
        int query_end = static_cast<int>(prompt.size());
        for (int i = query_end - 1; i >= query_lower; --i) {
            const auto text = piece(prompt[i]);
            if (text.find('?') == std::string::npos && text.find("？") == std::string::npos) {
                continue;
            }
            query_end = i + 1;
            for (int j = i - 1; j >= query_lower; --j) {
                const auto prior = piece(prompt[j]);
                if (llama_vocab_is_control(vocab, prompt[j]) ||
                    prior.find_first_of(".!?\n") != std::string::npos ||
                    prior.find("。") != std::string::npos || prior.find("！") != std::string::npos ||
                    prior.find("？") != std::string::npos) {
                    query_start = j + 1;
                    break;
                }
            }
            break;
        }
        archive_end = query_start;
        std::unordered_map<std::string, int> query;
        for (int i = query_start; i < query_end; ++i) {
            const auto word = term(prompt[i]);
            if (!word.empty()) {
                query.try_emplace(word, static_cast<int>(query.size()));
            }
        }

        std::vector<int> counts(query.size());
        matches.reserve(archive_end);
        std::unordered_map<llama_token, int> cache;
        for (int i = 0; i < archive_end; ++i) {
            const auto token = prompt[i];
            auto [entry, missing] = cache.try_emplace(token, -1);
            if (missing) {
                const auto found = query.find(term(token));
                if (found != query.end()) {
                    entry->second = found->second;
                }
            }
            const int id = entry->second;
            matches.push_back(id);
            if (id >= 0) {
                ++counts[id];
            }
        }
        for (int count : counts) {
            weights.push_back(std::log1p(double(archive_end) / (1.0 + count)));
        }
        seen.resize(weights.size());
    }

    std::vector<llama_token> retrieve(int old_end) {
        const int end = std::clamp(old_end, 0, archive_end);
        if (limit == 0 || end == 0) {
            return {};
        }
        if (end < limit) {
            // There is only one partial span. Its score changes as it grows.
            best_score = 0;
            consider(0, end);
        } else {
            if (next == 0) {
                best_score = 0;
            }
            // Inspect each full overlapping span once as it leaves the exact
            // window. Four token stride gives a passage surrounding a match.
            for (; next + limit <= end; next += 4) {
                consider(next, next + limit);
            }
        }
        if (best_score <= 0) {
            return {};
        }
        std::vector<llama_token> result;
        for (int i = best_start; i < best_end; ++i) {
            if (!llama_vocab_is_control(vocab, prompt[i])) {
                result.push_back(prompt[i]);
            }
        }
        return result;
    }

    json range() const {
        return best_score > 0 ? json::array({best_start, best_end}) : json(nullptr);
    }

    // HierGen's exact window can have several disjoint pieces of evidence.
    // Keep the original window unless two shorter windows cover additional
    // query terms under the same token budget. RecGen uses its legacy recall.
    std::vector<llama_token> retrieve_diverse(int old_end) {
        auto original = retrieve(old_end);
        restored_ranges = json::array();
        if (best_score > 0) restored_ranges.push_back({best_start, best_end});
        const int end = std::clamp(old_end, 0, archive_end);
        const int width = limit / 2;
        if (!width || end <= limit || original.empty()) return original;

        struct Window {
            int begin = 0;
            uint32_t terms = 0;
            double score = 0;
        };
        const auto score = [&](uint32_t terms) {
            double result = 0;
            while (terms) {
                const unsigned index = __builtin_ctz(terms);
                result += weights[index];
                terms &= terms - 1;
            }
            return result;
        };
        const auto visit = [&](const auto & consider_window) {
            std::array<int,32> counts{};
            uint32_t terms = 0;
            const auto bit = [](int id) { return uint32_t{1} << id; };
            for (int i = 0; i < end; ++i) {
                const int enter = matches[i];
                if (enter >= 0 && counts[enter]++ == 0) terms |= bit(enter);
                if (i >= width) {
                    const int leave = matches[i - width];
                    if (leave >= 0 && --counts[leave] == 0) terms &= ~bit(leave);
                }
                const int begin = i + 1 - width;
                if (begin >= 0 && (begin % 4 == 0 || i + 1 == end) && terms) {
                    consider_window(begin, terms);
                }
            }
        };
        Window first, second;
        visit([&](int begin, uint32_t terms) {
            const double value = score(terms);
            // Equal coverage often occurs on both sides of a label. Keep
            // the continuation after the label rather than earlier framing.
            if (value >= first.score) first = {begin, terms, value};
        });
        visit([&](int begin, uint32_t terms) {
            if (begin + width > first.begin && first.begin + width > begin) return;
            const double gain = score(terms & ~first.terms);
            if (gain > 0 && gain >= second.score) second = {begin, terms, gain};
        });
        if (second.score <= 0 || score(first.terms | second.terms) <= best_score + 1e-9) {
            return original;
        }

        if (first.begin > second.begin) std::swap(first, second);
        std::vector<llama_token> result;
        restored_ranges = json::array();
        for (const int begin : {first.begin, second.begin}) {
            restored_ranges.push_back({begin, begin + width});
            for (int i = begin; i < begin + width; ++i) {
                if (!llama_vocab_is_control(vocab, prompt[i])) result.push_back(prompt[i]);
            }
        }
        return result;
    }

    json restored() const { return restored_ranges; }

    int last_instruction_start(int maximum) const {
        const int end = static_cast<int>(prompt.size());
        const int lower = std::max(0,end-maximum);
        const auto user = marker("<|message_user|>");
        const auto stop = marker("<|end_message|>");
        const auto last_user = std::find(prompt.rbegin(),prompt.rend(),user);
        if (last_user == prompt.rend()) return end;
        const int user_start = static_cast<int>(last_user.base()-prompt.begin())-1;
        const auto user_end = std::find(prompt.begin()+user_start,prompt.end(),stop);
        const int content_end = static_cast<int>(user_end-prompt.begin());
        int newest_text = content_end;
        while (newest_text > user_start+1 &&
               piece(prompt[newest_text-1]).find_first_not_of(" \t\r\n") == std::string::npos) {
            --newest_text;
        }
        for (int i=newest_text-1; i>=std::max(lower,user_start+1); --i) {
            const auto text = piece(prompt[i]);
            if (text.find('\n') != std::string::npos) {
                return text.back() == '\n' ? i+1 : i;
            }
        }
        return std::max(lower,user_start);
    }

    // Record-oriented input needs the label and the value, which can be
    // separated by more than half a window. Score complete lines against the
    // final user paragraph and allow multiple records within a finite budget.
    std::vector<llama_token> retrieve_records(int old_end) {
        if (!limit || old_end <= 0) return {};
        const auto user = marker("<|message_user|>");
        const auto end_message = marker("<|end_message|>");
        const auto user_begin = std::find(prompt.rbegin(), prompt.rend(), user);
        if (user_begin == prompt.rend()) return retrieve_diverse(old_end);
        const int begin = static_cast<int>(user_begin.base() - prompt.begin());
        const int end = static_cast<int>(std::find(prompt.begin() + begin, prompt.end(), end_message) - prompt.begin());
        const int cutoff = std::min(old_end, end);
        if (cutoff <= begin) return retrieve_diverse(old_end);
        if (record_prompt_end != end) build_records(begin, end);
        if (records.empty()) return retrieve_diverse(old_end);

        std::vector<size_t> selected;
        uint32_t covered = 0;
        // Reserve space for three complete evidence records and a bounded
        // continuation of the record across the exact-window boundary.
        int remaining = 4 * limit;
        // Preserve the start of a short record that straddles the KV cut.
        // Its remainder is already present in the exact local window.
        int bridge = cutoff;
        for (const auto & record : records) {
            if (!record.excluded && record.start < cutoff && cutoff <= record.end &&
                record.end - record.start <= 2 * limit &&
                cutoff - record.start <= limit) {
                bridge = record.start;
                remaining -= cutoff - bridge;
                break;
            }
        }
        const bool focused_reference = std::count_if(records.begin(), records.end(), [&](const Record & record) {
            return record.has_reference && record.end <= bridge && !record.excluded && record.terms;
        }) >= 2;
        for (int slot = 0; slot < 3; ++slot) {
            double best = 0;
            size_t found = records.size();
            for (size_t i = 0; i < records.size(); ++i) {
                const auto & record = records[i];
                if (record.end > bridge || record.end - record.start > remaining || record.excluded ||
                    (focused_reference && !record.has_reference) ||
                    std::find(selected.begin(), selected.end(), i) != selected.end()) continue;
                const uint32_t new_terms = record.terms & ~covered;
                if (!new_terms) continue;
                const double value = (record.phrase_score + record_score(record.terms) +
                                      record_score(new_terms)) * (record.has_reference ? 2 : 1);
                if (value > best) {
                    best = value;
                    found = i;
                }
            }
            if (found == records.size()) break;
            const auto & record = records[found];
            covered |= record.terms;
            remaining -= record.end - record.start;
            selected.push_back(found);
        }
        if (selected.size() < 2 && std::none_of(records.begin(),records.end(),
                [](const Record & record) { return record.excluded; })) {
            auto legacy = retrieve_diverse(old_end);
            if (selected.empty() || restored_ranges.size() != 1 || legacy.size() != size_t(limit)) {
                return legacy;
            }
            const auto & record = records[selected.front()];
            // When the old window starts in the middle of a complete short
            // record, include its heading and keep the token budget fixed.
            // Do not realign unrelated or already complete windows.
            if (record.start >= best_start || best_start - record.start > limit / 4 ||
                best_start >= record.end || record.end > record.start + limit ||
                record.start + limit > cutoff) return legacy;
            const int stop = record.start + limit;
            if (std::any_of(prompt.begin()+record.start,prompt.begin()+stop,[&](llama_token token) {
                return llama_vocab_is_control(vocab,token);
            })) return legacy;
            restored_ranges = json::array({json::array({record.start,stop})});
            return {prompt.begin()+record.start,prompt.begin()+stop};
        }

        restored_ranges = json::array();
        std::vector<llama_token> result;
        const auto append = [&](int first, int last) {
            restored_ranges.push_back({first, last});
            result.insert(result.end(), prompt.begin() + first, prompt.begin() + last);
        };
        std::sort(selected.begin(), selected.end());
        for (size_t i : selected) append(records[i].start, records[i].end);
        if (bridge < cutoff) append(bridge, cutoff);
        return result;
    }

private:
    struct Record {
        int start, end;
        uint32_t terms;
        double phrase_score;
        bool excluded;
        bool has_reference;
    };

    llama_token marker(std::string_view text) const {
        llama_token token;
        return llama_tokenize(vocab, text.data(), text.size(), &token, 1, false, true) == 1
            ? token : LLAMA_TOKEN_NULL;
    }

    double record_score(uint32_t terms) const {
        double score = 0;
        while (terms) {
            const unsigned index = __builtin_ctz(terms);
            score += record_weights[index];
            terms &= terms - 1;
        }
        return score;
    }

    static std::vector<std::string> excluded_labels(const std::string & query) {
        std::vector<std::string> labels;
        static const std::regex english(
            R"((?:^|[.!?]\s+)(?:please\s+)?(?:ignore|omit|exclude|do not use)\s+(?:the\s+)?([^.!?,;]+))",
            std::regex::icase);
        for (std::sregex_iterator it(query.begin(),query.end(),english), end; it!=end; ++it) {
            const auto label = (*it)[1].str();
            if (label.size() <= 48) labels.push_back(label);
        }
        // Extract the object of an explicit exclusion from the user's text.
        // Match only the record heading, so an audit record describing an
        // exclusion does not itself become excluded.
        for (std::string_view verb : {"は除外", "を除外", "を採用しない", "は採用しない",
                                      "を使わない", "は使わない", "は採用せず"}) {
            const auto at = query.find(verb);
            if (at == std::string::npos) continue;
            size_t first = 0;
            for (std::string_view separator : {"。", "、", "\n"}) {
                const auto boundary = query.rfind(separator, at);
                if (boundary != std::string::npos) first = std::max(first,boundary+separator.size());
            }
            auto label = query.substr(first,at-first);
            for (std::string_view generic : {"の記録", "の文書", "の項目"}) {
                if (label.size() > generic.size() &&
                    label.compare(label.size()-generic.size(),generic.size(),generic)==0) {
                    label.resize(label.size()-generic.size());
                    break;
                }
            }
            if (!label.empty() && label.size() <= 36) labels.push_back(std::move(label));
        }
        return labels;
    }

    static std::string_view record_heading(std::string_view line) {
        const auto start = line.find_first_not_of(" \t\r");
        if (start == std::string_view::npos) return {};
        line.remove_prefix(start);
        for (const auto & shape : {std::pair{std::string_view("【"),std::string_view("】")},
                                   std::pair{std::string_view("["),std::string_view("]")}}) {
            if (line.compare(0,shape.first.size(),shape.first) != 0) continue;
            const auto end = line.find(shape.second,shape.first.size());
            if (end != std::string_view::npos)
                return line.substr(shape.first.size(),end-shape.first.size());
        }
        const auto end = line.find_first_of(":|\r\n");
        return end > 48 ? std::string_view{} : line.substr(0,end);
    }

    void build_records(int begin, int end) {
        record_prompt_end = end;
        records.clear();
        // Cache token pieces once, including newlines. Never re-tokenize
        // normalized text as evidence.
        std::unordered_map<llama_token,std::string> cache;
        std::vector<std::pair<int,int>> lines;
        int start = begin;
        for (int i = begin; i < end; ++i) {
            const auto token = prompt[i];
            auto [entry, inserted] = cache.try_emplace(token);
            if (inserted) entry->second = piece(token);
            if (entry->second.find('\n') != std::string::npos || llama_vocab_is_control(vocab, token)) {
                if (i + 1 > start) lines.push_back({start, i + 1});
                start = i + 1;
            }
        }
        if (start < end) lines.push_back({start, end});
        while (!lines.empty() && std::all_of(prompt.begin() + lines.back().first,
                 prompt.begin() + lines.back().second, [&](llama_token id) {
                     return cache.at(id).find_first_not_of(" \t\n\r") == std::string::npos;
                 })) lines.pop_back();
        if (lines.size() < 3) return;
        const int query_start = std::max(lines.back().first, end - 128);
        std::string query_text;
        for (int i = std::max(lines.back().first, end - 256); i < end; ++i) query_text += cache.at(prompt[i]);
        const auto labels = excluded_labels(query_text);
        static const std::regex reference_pattern(R"([[:alpha:]][[:alnum:]]{0,15}[-_][0-9][[:alnum:]-]{1,20})");
        std::vector<std::string> references;
        for (std::sregex_iterator it(query_text.begin(),query_text.end(),reference_pattern), last;
             it != last; ++it) references.push_back(it->str());
        std::unordered_map<std::string,int> query;
        std::unordered_map<uint64_t,int> phrases;
        const auto join = [](llama_token a, llama_token b) {
            return (static_cast<uint64_t>(a) << 32) | static_cast<uint32_t>(b);
        };
        for (int i = query_start; i < end; ++i) {
            const auto token = prompt[i];
            auto word = term(token);
            if (!word.empty() && query.size() < 32) query.try_emplace(std::move(word),query.size());
            if (i > query_start) phrases.try_emplace(join(prompt[i - 1], token),0);
        }
        if (query.empty()) return;
        std::unordered_map<llama_token,int> index;
        std::array<int,32> counts{};
        for (int i = begin; i < query_start; ++i) {
            auto [entry, added] = index.try_emplace(prompt[i], -1);
            if (added) {
                const auto word = query.find(term(prompt[i]));
                if (word != query.end()) entry->second = word->second;
            }
            if (entry->second >= 0) ++counts[entry->second];
            if (i > begin) {
                const auto hit = phrases.find(join(prompt[i-1], prompt[i]));
                if (hit != phrases.end()) ++hit->second;
            }
        }
        for (size_t i = 0; i < query.size(); ++i)
            record_weights[i] = std::log1p(double(query_start - begin) / (1.0 + counts[i]));
        for (const auto & line : lines) {
            const auto [a,b] = line;
            if (b > query_start || b-a < 3 || b-a > 2*limit ||
                std::any_of(prompt.begin()+a,prompt.begin()+b,[&](llama_token token) {
                    return llama_vocab_is_control(vocab,token);
                })) continue;
            uint32_t terms = 0;
            double score = 0;
            for (int i=a; i<b; ++i) {
                const int k = index.at(prompt[i]);
                if (k >= 0) terms |= uint32_t{1} << k;
                if (i > a) {
                    const auto p = phrases.find(join(prompt[i-1], prompt[i]));
                    if (p != phrases.end()) score += std::log1p(double(query_start-begin) / (1.0+p->second));
                }
            }
            std::string raw;
            for (int i = a; i < b; ++i) raw += cache.at(prompt[i]);
            const auto heading = record_heading(raw);
            const bool excluded = std::any_of(labels.begin(),labels.end(),[&](const std::string & label) {
                return heading.find(label) != std::string_view::npos;
            });
            const bool has_reference = std::any_of(references.begin(),references.end(),[&](const std::string & ref) {
                return raw.find(ref) != std::string::npos;
            });
            records.push_back({a,b,terms,score,excluded,has_reference});
        }
    }

    static bool word_char(unsigned char c) {
        return c >= 128 || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9');
    }

    std::string piece(llama_token token) const {
        char bytes[256];
        const int size = llama_token_to_piece(vocab, token, bytes, sizeof(bytes), 0, false);
        return size > 0 ? std::string(bytes, size) : std::string{};
    }

    std::string term(llama_token token) const {
        if (llama_vocab_is_control(vocab, token)) {
            return {};
        }
        std::string result;
        bool non_ascii = false;
        for (const unsigned char c : piece(token)) {
            if (!word_char(c)) {
                continue;
            }
            non_ascii |= c >= 128;
            result += c >= 'A' && c <= 'Z' ? char(c + ('a' - 'A')) : char(c);
        }
        return result.size() >= 3 || non_ascii ? result : std::string{};
    }

    void consider(int begin, int end) {
        std::fill(seen.begin(), seen.end(), false);
        double score = 0;
        for (int i = begin; i < end; ++i) {
            const int id = matches[i];
            if (id >= 0 && !seen[id]) {
                score += weights[id];
                seen[id] = true;
            }
        }
        if (score > 0 && score >= best_score) {
            best_score = score;
            best_start = begin;
            best_end = end;
        }
    }

    const llama_vocab * vocab;
    const std::vector<llama_token> & prompt;
    int limit;
    int archive_end = 0;
    std::vector<int8_t> matches;
    std::vector<double> weights;
    std::vector<bool> seen;
    int next = 0;
    int best_start = 0;
    int best_end = 0;
    double best_score = 0;
    json restored_ranges = json::array();
    int record_prompt_end = -1;
    std::array<double,32> record_weights{};
    std::vector<Record> records;
};

using TokenObserver = std::function<bool(const std::vector<llama_token> &)>;
using ResponseStarts = std::vector<std::vector<llama_token>>;

class ResponsePrefix {
public:
    explicit ResponsePrefix(ResponseStarts candidates) : starts(std::move(candidates)) {}

    llama_token sample(Session & session, llama_sampler * sampler, int vocabulary, int output_index = -1) {
        allowed.clear();
        for (const auto & start : starts) {
            allowed.push_back(start[position]);
        }
        const auto token = session.sample(sampler, vocabulary, allowed, output_index);
        const auto complete = [&](const auto & start) {
            return start[position] == token && start.size() == position + 1;
        };
        if (std::any_of(starts.begin(), starts.end(), complete)) {
            starts.clear();
        } else {
            starts.erase(std::remove_if(starts.begin(), starts.end(), [&](const auto & start) {
                return start[position] != token;
            }), starts.end());
        }
        ++position;
        return token;
    }

private:
    ResponseStarts starts;
    std::vector<llama_token> allowed;
    size_t position = 0;
};

struct TextBoundary {
    llama_token end = LLAMA_TOKEN_NULL;
    llama_token thinking = LLAMA_TOKEN_NULL;
    llama_token text = LLAMA_TOKEN_NULL;

    bool ends(const llama_vocab * vocab, llama_token token, bool & in_text) const {
        if (token == thinking) {
            in_text = false;
        } else if (token == text) {
            in_text = true;
        }
        return llama_vocab_is_eog(vocab, token) || (in_text && token == end);
    }
};

static json full_context(llama_model * model, const std::vector<llama_token> & prompt,
                         int budget, int threads, llama_sampler * sampler = nullptr,
                         const TextBoundary & boundary = {}, const TokenObserver & observe = {},
                         ResponseStarts starts = {}, const std::vector<llama_token> & draft = {}) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    double prefill_seconds = 0;
    // Inkling also stores short-convolution state. Retain enough snapshots
    // to roll that state back alongside the attention keys and values.
    const int rollback = draft.size() > 1 ? static_cast<int>(draft.size()) - 1 : 0;
    // Reserve room for ordinary answers before growing towards the caller's
    // full token budget. Cache allocation must not depend on the user supplying
    // a small output limit.
    int room = std::min(budget, 512);
    std::unique_ptr<Session> target;
    bool compact_kv = false;
    const auto allocate = [&](int snapshots) {
        target.reset();
        const int limit = static_cast<int>(prompt.size()) + room;
        try {
            target = std::make_unique<Session>(model, limit, threads, false, snapshots, compact_kv);
        } catch (const std::runtime_error &) {
            if (compact_kv) {
                throw;
            }
            compact_kv = true;
            target = std::make_unique<Session>(model, limit, threads, false, snapshots, compact_kv);
        }
        const auto before_prefill = Clock::now();
        target->append(prompt.data(), prompt.size());
        target->synchronize();
        prefill_seconds += std::chrono::duration<double>(Clock::now() - before_prefill).count();
    };
    allocate(rollback);
    const double initial_prefill_seconds = prefill_seconds;
    const auto * vocab = llama_model_get_vocab(model);
    const int vocabulary = llama_vocab_n_tokens(vocab);
    ResponsePrefix prefix(std::move(starts));
    std::vector<llama_token> tokens;
    bool stopped = false;
    bool in_text = true;
    size_t accepted = 0;
    auto sampled_first = started, sampled_last = started;
    const auto commit = [&](llama_token token) {
        sampled_last = Clock::now();
        if (tokens.empty()) {
            sampled_first = sampled_last;
        }
        tokens.push_back(token);
        stopped = boundary.ends(vocab, token, in_text) || (observe && !observe(tokens));
    };

    if (!draft.empty()) {
        const auto first = prefix.sample(*target, sampler, vocabulary);
        commit(first);
        if (first == draft.front()) {
            ++accepted;
            if (!stopped && draft.size() > 1) {
                // Verify the remaining proposal in one causal batch. Only the
                // target sampler advances. Discard speculative KV on mismatch.
                target->append_draft(draft.data(), draft.size() - 1);
                for (size_t i = 1; i < draft.size(); ++i) {
                    const auto token = prefix.sample(*target, sampler, vocabulary, i - 1);
                    commit(token);
                    if (token == draft[i]) {
                        ++accepted;
                    }
                    if (stopped) {
                        break;
                    }
                    if (token != draft[i]) {
                        if (!target->discard_after(prompt.size() + i)) {
                            target->reset();
                            target->append(prompt.data(), prompt.size());
                            target->append(tokens.data(), i);
                        }
                        break;
                    }
                }
            }
        }
    }
    while (!stopped && tokens.size() < static_cast<size_t>(budget)) {
        if (!tokens.empty()) {
            if (target->position == static_cast<llama_pos>(prompt.size()) + room) {
                room = std::min(budget, room * 2);
                allocate(0);
                target->append(tokens.data(), tokens.size() - 1);
            }
            target->step(tokens.back());
        }
        commit(prefix.sample(*target, sampler, vocabulary));
    }
    if (!stopped && !tokens.empty() && target->position < static_cast<llama_pos>(prompt.size()) + room) {
        target->step(tokens.back());
    }
    return {{"mode", "baseline"}, {"tokens", tokens}, {"text", detokenize(vocab, tokens)},
            {"global_positions", target->position}, {"prompt_tokens", prompt.size()}, {"stopped", stopped},
            {"draft_proposed", draft.size()}, {"draft_accepted", accepted},
            {"prefill_seconds", initial_prefill_seconds},
            {"first_seconds", std::chrono::duration<double>(sampled_first - started).count()},
            {"decode_seconds", std::chrono::duration<double>(sampled_last - sampled_first).count()},
            {"total_seconds", std::chrono::duration<double>(Clock::now() - started).count()},
            {"kv_type", compact_kv ? "q8_0" : "f16"}};
}

static json recgen(Weights & weights, llama_model * model, const std::vector<llama_token> & prompt,
                   int chunk, int history_limit, int recall_limit, int budget, int threads,
                   llama_sampler * sampler = nullptr, const TextBoundary & boundary = {},
                   const TokenObserver & observe = {}, ResponseStarts starts = {}) {
    const int complete = static_cast<int>(prompt.size()) / chunk;
    const float scale = rms(weights.embedding(prompt.front()));
    require(std::isfinite(scale) && scale > 0, "invalid original embedding RMS");
    Session coarse(model, std::max(1, static_cast<int>((prompt.size() + budget) / chunk)), threads);
    const auto * vocab = llama_model_get_vocab(model);
    PromptRecall recall(vocab, prompt, recall_limit);
    // One parent prefix, retrieved span, recent history, and at most chunk - 1 new positions.
    Session local(model, recall_limit + history_limit + chunk + 1, threads);
    std::vector<std::vector<float>> states;
    states.reserve(chunk);
    int consumed = complete * chunk;
    int coarse_prefixes = 0;
    int recall_prefixes = 0;
    int max_retrieved = 0;
    std::vector<llama_token> history(
        prompt.begin() + std::max(0, consumed - history_limit), prompt.begin() + consumed);
    const auto remember = [&](llama_token token) {
        ++consumed;
        if (history_limit > 0) {
            if (static_cast<int>(history.size()) == history_limit) {
                history.erase(history.begin());
            }
            history.push_back(token);
        }
    };
    const auto start_chunk = [&] {
        local.reset();
        if (coarse.position > 0 && consumed > static_cast<int>(history.size())) {
            local.step(at_scale(coarse.hidden(), scale));
            ++coarse_prefixes;
        }
        const auto retrieved = recall.retrieve(consumed - static_cast<int>(history.size()));
        if (!retrieved.empty()) {
            local.append(retrieved.data(), static_cast<int>(retrieved.size()));
            ++recall_prefixes;
            max_retrieved = std::max(max_retrieved, static_cast<int>(retrieved.size()));
        }
        if (!history.empty()) {
            local.append(history.data(), static_cast<int>(history.size()));
        }
    };

    constexpr int prefill_batch = 128;
    std::vector<std::vector<float>> latents;
    latents.reserve(prefill_batch);
    for (int block = 0; block < complete; ++block) {
        for (int offset = 0; offset < chunk; ++offset) {
            states.push_back(weights.embedding(prompt[block * chunk + offset]));
        }
        latents.push_back(chunk_summary(states, scale));
        states.clear();
        const bool final_batch = block + 1 == complete;
        if (final_batch || static_cast<int>(latents.size()) == prefill_batch) {
            coarse.prefill_latents(latents, final_batch);
            latents.clear();
        }
    }
    start_chunk();
    for (size_t i = complete * chunk; i < prompt.size(); ++i) {
        states.push_back(local.position == 0 ? weights.embedding(prompt[i]) : local.hidden());
        local.step(prompt[i]);
        remember(prompt[i]);
    }

    std::vector<llama_token> tokens;
    int local_peak = local.position;
    int recursive_updates = 0;
    bool stopped = false;
    bool in_text = true;
    ResponsePrefix prefix(std::move(starts));
    for (int i = 0; i < budget; ++i) {
        const auto token = prefix.sample(local, sampler, llama_vocab_n_tokens(vocab));
        tokens.push_back(token);
        if (boundary.ends(vocab, token, in_text)) {
            stopped = true;
            break;
        }
        if (observe && !observe(tokens)) {
            stopped = true;
            break;
        }
        // The hidden row that predicted this token is its top-down reconstruction.
        states.push_back(local.hidden());
        remember(token);
        if (static_cast<int>(states.size()) == chunk) {
            coarse.step(chunk_summary(states, scale));
            ++recursive_updates;
            if (consumed == static_cast<int>(history.size())) {
                local.step(token);
            } else {
                start_chunk();
            }
            states.clear();
        } else {
            local.step(token);
        }
        local_peak = std::max(local_peak, local.position);
    }
    require(local_peak <= recall_limit + history_limit + chunk &&
                coarse.position == complete + recursive_updates,
            "RecGen violated its position budget");
    return {{"mode", "recgen"}, {"tokens", tokens}, {"text", detokenize(vocab, tokens)},
            {"prompt_tokens", prompt.size()}, {"stopped", stopped},
            {"prefill_chunks", complete}, {"recursive_updates", recursive_updates},
            {"global_positions", coarse.position}, {"max_local_positions", local_peak},
            {"coarse_prefixes", coarse_prefixes}, {"exact_history_limit", history_limit},
            {"recall_prefixes", recall_prefixes}, {"max_retrieved_positions", max_retrieved},
            {"recall_source_range", recall.range()}};
}

#include "hiergen_model.h"
#include "photon_retrofit.h"

static json receive_bundle_config() {
    std::string line;
    require(bool(std::getline(std::cin, line)), "missing PHOTON bundle initialization");
    auto manifest = json::parse(line);
    require(manifest.at("format") == portable_format, "unsupported PHOTON bundle configuration");
    const auto source = manifest.at("source").at("path").get<std::string>();
    const auto weights = manifest.at("hierarchy").at("weights").get<std::string>();
    require(fs::u8path(source).is_absolute() && fs::u8path(weights).is_absolute(), "invalid PHOTON cache paths");
    return manifest;
}

static std::vector<llama_token> tokenize(llama_model * model, const std::string & text, int prompt_limit) {
    require(!text.empty() && text.size() <= 4 * 1024 * 1024, "invalid prompt size");
    const auto * vocab = llama_model_get_vocab(model);
    const int count = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, true, true);
    require(count > 0 && count <= prompt_limit, "prompt exceeds the model context");
    std::vector<llama_token> prompt(count);
    require(llama_tokenize(vocab, text.data(), text.size(), prompt.data(), count, true, true) == count,
            "could not tokenize the prompt");
    return prompt;
}

class Runtime {
public:
    explicit Runtime(json config, bool cuda = false, int gpu_layers = -1)
        : manifest(std::move(config)), weights(fs::u8path(manifest.at("source").at("path").get<std::string>()),
                                                  manifest.at("format") == portable_format),
          model(load_checked(cuda, gpu_layers)) {
        const auto & version = manifest.at("format");
        if (version == hiergen_format || version == portable_format ||
            version == retrofit_format || version == retrofit_pooling_format ||
            version == retrofit_split_pooling_format) {
            const auto & description = manifest.at("hierarchy");
            const auto path = fs::u8path(description.at("weights").get<std::string>());
            if (version != hiergen_format && version != portable_format) {
                retrofit = std::make_unique<RetrofitHierarchy>(path, weights.width, description);
            } else {
                learned = std::make_unique<LearnedHierarchy>(path, weights.width, description);
            }
        }
    }

    bool portable_mode() const { return manifest.at("format") == portable_format; }

    json generate(const std::vector<llama_token> & prompt, int budget, int threads,
                  llama_sampler * sampler = nullptr, const TextBoundary & boundary = {},
                  const TokenObserver & observe = {}, ResponseStarts starts = {}) {
        if (learned) {
            return hiergen(*learned, weights, model.get(), prompt, budget, threads, sampler, boundary,
                           observe, std::move(starts));
        }
        if (retrofit) {
            return generate_retrofit(*retrofit, weights, model.get(), prompt, budget, threads, sampler,
                                     boundary, observe, std::move(starts));
        }
        if (manifest.at("format") != format) {
            return generate_hierarchy(prompt, budget, threads, sampler, boundary, observe, std::move(starts));
        }
        const int count = std::min(budget, manifest.at("verification").at("draft_tokens").get<int>());
        std::vector<llama_token> draft;
        try {
            draft = generate_hierarchy(prompt, count, threads, nullptr, boundary, {}, starts)
                        .at("tokens").get<std::vector<llama_token>>();
        } catch (const std::runtime_error & error) {
            // The hierarchy is optional for a validated answer.
            std::cerr << "PHOTON draft unavailable: " << error.what() << '\n';
        }
        auto result = full_context(model.get(), prompt, budget, threads, sampler, boundary, observe,
                                   std::move(starts), draft);
        result["mode"] = "verified";
        return result;
    }

    json generate_hierarchy(const std::vector<llama_token> & prompt, int budget, int threads,
                            llama_sampler * sampler = nullptr, const TextBoundary & boundary = {},
                            const TokenObserver & observe = {}, ResponseStarts starts = {}) {
        require(!learned && !retrofit, "trained PHOTON manifest uses HierGen; use configured mode");
        return recgen(weights, model.get(), prompt, manifest.at("chunk_size").get<int>(),
                      manifest.at("exact_history").get<int>(), manifest.value("recall_tokens", 0),
                      budget, threads, sampler, boundary, observe, std::move(starts));
    }

    llama_model * get() const { return model.get(); }

    json retrofit_study(const std::vector<llama_token> & prompt, llama_token target, int threads,
                        bool study_retention = false) {
        require(bool(retrofit), "study requires a retrofit manifest");
        const auto * vocab = llama_model_get_vocab(model.get());
        json scores;
        generate_retrofit(*retrofit, weights, model.get(), prompt, 1, threads,
                          nullptr, {}, {}, {}, &scores, target, nullptr, false, nullptr, study_retention);
        Session flat(model.get(), prompt.size(), threads, false);
        flat.append(prompt.data(), prompt.size());
        scores["flat"] = retrofit_token_score(flat.logits(llama_vocab_n_tokens(vocab)), target);
        for (auto & score : scores) {
            const auto token = score.at("argmax").get<llama_token>();
            score["argmax_text"] = detokenize(vocab, {token}, true);
        }
        return {{"tokens", prompt.size()}, {"target", target}, {"scores", scores},
                {"target_text", detokenize(vocab, {target}, true)}};
    }

    json probe_state_footprint(const std::vector<llama_token> & prompt, int budget, int threads, bool reference) {
        if (reference) {
            Session flat(model.get(), prompt.size() + budget, threads, false);
            const auto started = std::chrono::steady_clock::now();
            flat.append(prompt.data(), prompt.size());
            flat.synchronize();
            const auto prefilled = std::chrono::steady_clock::now();
            return {{"mode", "original_gguf"}, {"prompt_tokens", prompt.size()},
                    {"prefill_seconds", std::chrono::duration<double>(prefilled - started).count()},
                    {"sessions", {{"flat", flat.state_footprint()}}}, {"retained_latent_bytes", 0}};
        }
        require(bool(retrofit), "state footprint requires a retrofit manifest");
        json study;
        generate_retrofit(*retrofit, weights, model.get(), prompt, budget, threads,
                          nullptr, {}, {}, {}, nullptr, LLAMA_TOKEN_NULL, &study);
        return study;
    }

    json probe_first_transition(const std::vector<llama_token> & tokens, int split, int threads) {
        require(bool(retrofit) && tokens.size() == static_cast<size_t>(retrofit->levels.front().chunk) &&
                    split > 0 && split < tokens.size(),
                "first transition requires exactly one chunk and a split inside it");
        const auto * vocab = llama_model_get_vocab(model.get());
        const int vocabulary = llama_vocab_n_tokens(vocab);
        require(std::all_of(tokens.begin(), tokens.end(), [&](llama_token token) {
            return token >= 0 && token < vocabulary;
        }), "first transition input contains an invalid token");
        const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + split);
        const std::vector<llama_token> forced(tokens.begin() + split, tokens.end());
        require(std::none_of(forced.begin(), forced.end(), [&](llama_token token) {
            return llama_vocab_is_eog(vocab, token);
        }), "forced continuation must not contain end-of-generation tokens");
        json transition;
        auto generated = generate_retrofit(*retrofit, weights, model.get(), prefix, forced.size() + 1, threads,
                                           nullptr, {}, {}, {forced}, nullptr, LLAMA_TOKEN_NULL, nullptr, false,
                                           &transition);
        const auto emitted = generated.at("tokens").get<std::vector<llama_token>>();
        require(!transition.is_null() && emitted.size() == forced.size() + 1 &&
                    std::equal(forced.begin(), forced.end(), emitted.begin()),
                "first transition did not consume the forced continuation");
        auto prefilled = first_retrofit_logits(tokens, threads);
        Session reference(model.get(), tokens.size(), threads, false);
        reference.append(tokens.data(), tokens.size());
        const auto logits = reference.logits(vocabulary);
        const auto target = static_cast<llama_token>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        const auto learned = prefilled.at("local_prefix").get<RetrofitHierarchy::Rows>();
        Session local(model.get(), learned.size() + 8, threads, false);
        json boundary_context = json::object();
        for (const int retained : {1, 4, 8}) {
            if (tokens.size() < static_cast<size_t>(retained)) {
                continue;
            }
            RetrofitHierarchy::Rows suffix;
            for (auto token = tokens.end() - retained; token != tokens.end(); ++token) {
                suffix.push_back(weights.normalized_embedding(*token));
            }
            auto conditioned = learned;
            conditioned.insert(conditioned.end(), suffix.begin(), suffix.end());
            local.reset();
            local.append_latents(conditioned);
            auto with_condition = local.logits(vocabulary);
            local.reset();
            local.append_latents(suffix);
            boundary_context[std::to_string(retained)] = {
                {"condition_and_suffix", with_condition}, {"suffix_only", local.logits(vocabulary)}};
        }
        return {{"tokens", tokens}, {"split", split}, {"incremental", std::move(transition)},
                {"prefilled", {{"logits", prefilled.at("logits")},
                               {"preceding_parent", prefilled.at("preceding_parent")}}},
                {"reference_logits", logits}, {"reference_argmax", target},
                {"boundary_context", std::move(boundary_context)},
                {"parent_variants", retrofit_study(tokens, target, threads)}};
    }

    json probe_pair_choice(const std::vector<llama_token> & tokens, const std::array<llama_token, 2> & choices,
                          int threads, bool reference) {
        const int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const auto valid = [vocabulary](llama_token token) { return token >= 0 && token < vocabulary; };
        require(!tokens.empty() && std::all_of(tokens.begin(), tokens.end(), valid) &&
                    choices[0] != choices[1] && std::all_of(choices.begin(), choices.end(), valid),
                "invalid paired choice tokens");
        std::vector<float> logits;
        if (reference) {
            Session flat(model.get(), tokens.size(), threads, false);
            flat.append(tokens.data(), tokens.size());
            logits = flat.logits(vocabulary);
        } else {
            require(bool(retrofit), "paired choice requires a retrofit manifest");
            json diagnostic;
            generate_retrofit(*retrofit, weights, model.get(), tokens, 1, threads, nullptr, {}, {}, {},
                              &diagnostic);
            logits = diagnostic.at("logits").get<std::vector<float>>();
        }
        return {{"input_tokens", tokens.size()}, {"choices", choices},
                {"correct", retrofit_token_score(logits, choices[0])},
                {"alternative", retrofit_token_score(logits, choices[1])},
                {"correct_log_odds", double(logits[choices[0]]) - logits[choices[1]]}};
    }

    json probe_without_initial_prefix(const std::vector<llama_token> & prompt, int budget, int threads,
                                      llama_sampler * sampler, const TextBoundary & boundary,
                                      ResponseStarts starts) {
        require(bool(retrofit), "initial prefix ablation requires a retrofit");
        auto result = generate_retrofit(*retrofit, weights, model.get(), prompt, budget, threads, sampler,
                                        boundary, {}, std::move(starts), nullptr, LLAMA_TOKEN_NULL, nullptr, true);
        result["initial_prefix_ablated"] = true;
        return result;
    }

    json probe_local_start_logits(const std::vector<llama_token> & prompt, int threads) {
        require(bool(retrofit) && !prompt.empty(), "local start probe requires a retrofit and input");
        const auto & fine = retrofit->levels.front();
        require(prompt.size() < static_cast<size_t>(fine.chunk), "input already contains a complete chunk");
        const int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        RetrofitHierarchy::Rows embeddings;
        for (const auto token : prompt) {
            embeddings.push_back(weights.normalized_embedding(token));
        }
        Session local(model.get(), fine.prefix + fine.chunk, threads, false);
        local.append(prompt.data(), prompt.size());
        json scores = {{"token_ids", local.logits(vocabulary)}};
        local.reset();
        local.append_latents(embeddings);
        scores["normalized_embeddings"] = local.logits(vocabulary);
        local.reset();
        local.position = fine.prefix;
        local.append_latents(embeddings);
        scores["position_offset"] = local.logits(vocabulary);
        const auto with_prefix = [&](RetrofitHierarchy::Rows slots) {
            local.reset();
            slots.insert(slots.end(), embeddings.begin(), embeddings.end());
            local.append_latents(slots);
            return local.logits(vocabulary);
        };
        scores["zero_prefix"] = with_prefix(RetrofitHierarchy::Rows(fine.prefix,
            RetrofitHierarchy::Row(weights.width, 0.0f)));
        scores["learned_prefix"] = with_prefix(fine.condition(fine.start));
        return {{"prompt_tokens", prompt.size()}, {"prefix_positions", fine.prefix}, {"scores", std::move(scores)}};
    }

    json probe_embedding_logits(const std::vector<llama_token> & prompt, int threads, bool layer_states) {
        require(!prompt.empty() && prompt.size() <= 512, "embedding probe expects 1 to 512 input tokens");
        const auto vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        json layer_outputs = json::object();
        const auto capture = [](ggml_tensor * tensor, bool ask, void * data) -> bool {
            const std::string_view name(ggml_get_name(tensor));
            const bool experts = name.substr(0, 13) == "ffn_moe_topk-" && tensor->type == GGML_TYPE_I32;
            const bool hidden = (name.substr(0, 6) == "l_out-" || name == "result_norm" ||
                                 name.substr(0, 8) == "ffn_inp-" || name.substr(0, 8) == "ffn_out-") &&
                                tensor->type == GGML_TYPE_F32;
            const bool selected = (experts || hidden) && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
                                  tensor->nb[0] == ggml_type_size(tensor->type);
            if (ask) {
                return selected;
            }
            if (selected && experts) {
                std::vector<int32_t> row(tensor->ne[0]);
                ggml_backend_tensor_get(tensor, row.data(), (tensor->ne[1] - 1) * tensor->nb[1],
                                        row.size() * sizeof(int32_t));
                (*static_cast<json *>(data))[std::string(name)].push_back(std::move(row));
            } else if (selected) {
                std::vector<float> row(tensor->ne[0]);
                ggml_backend_tensor_get(tensor, row.data(), (tensor->ne[1] - 1) * tensor->nb[1],
                                        row.size() * sizeof(float));
                (*static_cast<json *>(data))[std::string(name)].push_back(std::move(row));
            }
            return true;
        };
        Session tokens(model.get(), prompt.size(), threads, false, 0, false,
                       layer_states ? +capture : nullptr, &layer_outputs);
        tokens.append(prompt.data(), prompt.size());
        RetrofitHierarchy::Rows embeddings;
        embeddings.reserve(prompt.size());
        for (const auto token : prompt) {
            embeddings.push_back(weights.normalized_embedding(token));
        }
        Session latents(model.get(), prompt.size(), threads, false);
        latents.append_latents(embeddings);
        json result = {{"input_ids", prompt}, {"token_logits", tokens.logits(vocabulary)},
                       {"embedding_logits", latents.logits(vocabulary)}};
        if (layer_states) {
            result["layer_outputs"] = std::move(layer_outputs);
        }
        return result;
    }

    json first_retrofit_logits(const std::vector<llama_token> & prompt, int threads) {
        require(bool(retrofit), "first-logit probe requires a retrofit manifest");
        json diagnostic;
        auto result = generate_retrofit(*retrofit, weights, model.get(), prompt, 1, threads,
                                        nullptr, {}, {}, {}, &diagnostic);
        result.update(diagnostic);
        result["input_ids"] = prompt;
        return result;
    }

private:
    Model load_checked(bool cuda, int gpu_layers) {
        require(weights.identity == manifest.at("source"), "source GGUF metadata changed");
        Model loaded = load_model(weights.path, cuda, gpu_layers);
        const bool projected = manifest.contains("compatibility") &&
            manifest.at("compatibility").value("hidden_interface", "direct") == "backend-result";
        require(llama_model_n_embd_inp(loaded.get()) == weights.width &&
                    (llama_model_n_embd_out(loaded.get()) == weights.width || projected),
                "runtime embedding width differs from GGUF");
        return loaded;
    }

    json manifest;
    Weights weights;
    Model model;
    std::unique_ptr<LearnedHierarchy> learned;
    std::unique_ptr<RetrofitHierarchy> retrofit;
};

static void write_json(const json & value) {
    std::cout << value.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
}

static void check_portable(const char * path) {
    Weights weights(fs::u8path(path), true);
    const auto model = load_model(weights.path, false);
    require(llama_model_has_decoder(model.get()) && !llama_model_has_encoder(model.get()) &&
                !llama_model_is_diffusion(model.get()),
            "PHOTON HierGen requires an autoregressive text decoder");
    require(llama_model_n_embd_inp(model.get()) == weights.width,
            "base model needs a model-specific input projection");
    require(llama_model_n_ctx_train(model.get()) >= 8, "insufficient base context");
    const auto * vocab = llama_model_get_vocab(model.get());
    const int vocab_size = llama_vocab_n_tokens(vocab);
    require(vocab_size > 0, "base model has no text vocabulary");
    const auto tokens = tokenize(model.get(), "A short test: alpha 123. 次の手順", 128);
    const int sampled = std::min<int>(tokens.size(), 8);
    Session by_id(model.get(), sampled, 2, true);
    Session by_vector(model.get(), sampled, 2, true);
    double max_error = 0;
    double squared_error = 0;
    double squared_logits = 0;
    for (int i = 0; i < sampled; ++i) {
        by_id.step(tokens[i]);
        by_vector.step(weights.normalized_embedding(tokens[i]));
        const auto expected = by_id.logits(vocab_size);
        const auto actual = by_vector.logits(vocab_size);
        const auto hidden = by_vector.hidden();
        require(std::all_of(hidden.begin(),hidden.end(),[](float x) { return std::isfinite(x); }),
                "non-finite hidden state in embedding input mode");
        for (int j = 0; j < vocab_size; ++j) {
            require(std::isfinite(expected[j]) && std::isfinite(actual[j]),
                    "non-finite logits during embedding input check");
            const double error = static_cast<double>(expected[j]) - actual[j];
            max_error = std::max(max_error, std::abs(error));
            squared_error += error * error;
            squared_logits += static_cast<double>(expected[j]) * expected[j];
        }
    }
    const double relative_error = std::sqrt(squared_error / std::max(1.0e-30,squared_logits));
    const bool matches_tokens = max_error <= 0.05 && relative_error <= 0.005;
    if (!matches_tokens) {
        require(weights.token_conditioned,
                "direct embeddings do not reproduce token input; model-specific preprocessor required");
        // Per-layer tables use token identity for text. The backend supplies
        // its own neutral identity for continuous latents. Validate that
        // the latent input affects the logits after returning to text.
        require(tokens.size() >= 2, "insufficient tokens for latent input check");
        by_id.reset();
        by_vector.reset();
        auto latent = weights.normalized_embedding(tokens.front());
        by_id.step(latent);
        for (auto & value : latent) value = -value;
        by_vector.step(latent);
        by_id.step(tokens[1]);
        by_vector.step(tokens[1]);
        const auto first = by_id.logits(vocab_size);
        const auto second = by_vector.logits(vocab_size);
        double effect = 0;
        for (int i = 0; i < vocab_size; ++i) {
            require(std::isfinite(first[i]) && std::isfinite(second[i]), "non-finite mixed latent/text logits");
            effect = std::max(effect, std::abs(double(first[i]) - second[i]));
        }
        require(effect > 1e-4, "backend ignores the continuous latent input");
    }
    write_json({{"source",weights.identity}, {"sampled_tokens",sampled},
                {"logits_max_abs_error",max_error},{"logits_relative_l2",relative_error},
                {"embedding_interface",matches_tokens ? "direct" : "token-conditioned"},
                {"hidden_interface",llama_model_n_embd_out(model.get()) == weights.width
                    ? "direct" : "backend-result"},
                {"context",llama_model_n_ctx_train(model.get())}});
}

static void calibrate_portable(const char * path, int threads, bool cuda) {
    Weights weights(fs::u8path(path), true);
    const auto model = load_model(weights.path, cuda);
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            const auto request = json::parse(line);
            const auto description = request.at("hierarchy");
            const LearnedHierarchy hierarchy(fs::u8path(description.at("weights").get<std::string>()),
                                             weights.width, description);
            const auto & rows = request.at("examples");
            double loss = 0;
            size_t count = 0;
            for (const auto & row : rows) {
                auto ids = row.at("ids").get<std::vector<llama_token>>();
                const auto offset = row.at("prompt_tokens").get<size_t>();
                require(offset >= static_cast<size_t>(hierarchy.chunk) && offset < ids.size(),
                        "calibration row must contain compressed prompt and a response");
                std::vector<llama_token> response(ids.begin() + offset, ids.end());
                ids.resize(offset);
                loss += hiergen(hierarchy, weights, model.get(), ids, response.size(), threads,
                                nullptr, {}, {}, {}, &response).at("teacher_nll").get<double>();
                count += response.size();
            }
            require(count > 0 && std::isfinite(loss), "invalid native calibration result");
            write_json({{"tokens", count}, {"nll", loss / count}});
        } catch (const std::exception & error) {
            write_json({{"error", error.what()}});
        }
    }
}

static void tokenize_portable(const char * path) {
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.vocab_only = true;
    Model model(llama_model_load_from_file(path,params),llama_model_free);
    require(bool(model), "llama.cpp could not load the source vocabulary");
    std::string line;
    while (std::getline(std::cin,line)) {
        const auto item = json::parse(line);
        const auto prompt = item.at("prompt").get<std::string>();
        const auto response = item.at("response").get<std::string>();
        // Vocab-only loads do not initialize a decoder's context metadata.
        constexpr int bound = 1048576;
        const auto first = tokenize(model.get(),prompt,bound);
        const auto joined = tokenize(model.get(),prompt+response,bound);
        require(first.size() < joined.size() && std::equal(first.begin(),first.end(),joined.begin()),
                "response must begin on a token boundary and contain at least one token");
        write_json({{"ids",joined},{"prompt_tokens",first.size()}});
    }
}

static void run(json config, int budget, int threads, bool cuda) {
    Runtime runtime(std::move(config), cuda);
    const std::string text{std::istreambuf_iterator<char>(std::cin), {}};
    const auto prompt = tokenize(runtime.get(), text, llama_model_n_ctx_train(runtime.get()) - budget);

    write_json(runtime.generate(prompt, budget, threads));
}

// Keep the short suffix that the tokenizer's punctuation cleanup can still
// rewrite. Raw byte frames let the gateway assemble split UTF-8 characters.
class TokenStream {
public:
    bool emit(const std::string & text, bool final = false) {
        if (cancelled) {
            return false;
        }
        constexpr size_t suffix = 4;
        const size_t end = final ? text.size() : text.size() > suffix ? text.size() - suffix : 0;
        require(text.compare(0, committed.size(), committed) == 0, "unstable decoded token prefix");
        if (end <= committed.size()) {
            return true;
        }
        const std::vector<uint8_t> bytes(text.begin() + committed.size(), text.begin() + end);
        committed.assign(text, 0, end);
        write_json({{"piece", bytes}});
        std::string command;
        require(bool(std::getline(std::cin, command)) && (command == "continue" || command == "stop"),
                "invalid stream acknowledgement");
        cancelled = command == "stop";
        return !cancelled;
    }

private:
    std::string committed;
    bool cancelled = false;
};

static void worker(json config, int context, int threads, bool cuda, bool offline_probe = false) {
    int gpu_layers = -1;
    if (offline_probe && cuda) {
        if (const char * layers = std::getenv("SHINO_PHOTON_PROBE_GPU_LAYERS")) {
            gpu_layers = argument(layers, 1, 256);
        }
    }
    Runtime runtime(std::move(config), cuda, gpu_layers);
    const auto * vocab = llama_model_get_vocab(runtime.get());
    const bool portable = runtime.portable_mode();
    const auto control_token = [vocab,portable](std::string_view marker) {
        llama_token token = LLAMA_TOKEN_NULL;
        const auto count = llama_tokenize(vocab,marker.data(),marker.size(),&token,1,false,true);
        if (portable && count != 1) return LLAMA_TOKEN_NULL;
        require(count == 1,
                "missing Inkling control token");
        return token;
    };
    const TextBoundary text_boundary{
        control_token("<|end_message|>"), control_token("<|content_thinking|>"), control_token("<|content_text|>"),
    };
    const int context_limit = std::min(context, llama_model_n_ctx_train(runtime.get()));
    write_json({{"ready", true}, {"device", cuda ? "cuda" : "cpu"}, {"framed_tools", !portable}});
    std::string line;
    while (std::getline(std::cin, line)) {
        int budget;
        bool stream, framed, stop_at_text_end, reference, omit_initial_prefix;
        std::vector<llama_token> prompt;
        ResponseStarts starts;
        float temperature, top_p;
        uint32_t seed;
        try {
            const auto request = json::parse(line);
            if (offline_probe && request.contains("study_pair_choices")) {
                const auto tokens = request.at("input_ids").get<std::vector<llama_token>>();
                const auto choices = request.at("study_pair_choices").get<std::vector<llama_token>>();
                require(tokens.size() < context_limit && choices.size() == 2,
                        "paired choice exceeds context or does not have two options");
                write_json(runtime.probe_pair_choice(tokens, {choices[0], choices[1]}, threads,
                    request.value("reference", false)));
                continue;
            }
            if (offline_probe && request.contains("first_transition_split")) {
                write_json(runtime.probe_first_transition(request.at("input_ids").get<std::vector<llama_token>>(),
                    request.at("first_transition_split").get<int>(), threads));
                continue;
            }
            if (offline_probe && request.contains("study_target_token")) {
                const auto tokens = request.at("input_ids").get<std::vector<llama_token>>();
                const auto target = request.at("study_target_token").get<llama_token>();
                const int vocabulary = llama_vocab_n_tokens(vocab);
                require(!tokens.empty() && tokens.size() < context_limit && target >= 0 && target < vocabulary &&
                            std::all_of(tokens.begin(), tokens.end(), [vocabulary](llama_token token) {
                                return token >= 0 && token < vocabulary;
                            }), "invalid tokenized study request");
                write_json(runtime.retrofit_study(tokens, target, threads,
                                                  request.value("study_retention", false)));
                continue;
            }
            if (offline_probe && request.contains("teacher_positions")) {
                const auto positions = request.at("teacher_positions").get<std::vector<int>>();
                const auto tokens = request.at("input_ids").get<std::vector<llama_token>>();
                const int vocabulary = llama_vocab_n_tokens(vocab);
                require(!positions.empty() && positions.size() <= 64 && positions.front() > 0 &&
                            std::adjacent_find(positions.begin(), positions.end(), std::greater_equal<int>()) ==
                                positions.end() &&
                            positions.back() < tokens.size() && tokens.size() <= context_limit &&
                            std::all_of(tokens.begin(), tokens.end(), [vocabulary](llama_token token) {
                                return token >= 0 && token < vocabulary;
                            }), "invalid native teacher request");
                std::vector<float> normalized;
                const auto capture = [](ggml_tensor * tensor, bool ask, void * data) -> bool {
                    if (std::string_view(ggml_get_name(tensor)) != "result_norm") {
                        return false;
                    }
                    if (!ask) {
                        require(tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor),
                                "unexpected native teacher state storage");
                        auto & values = *static_cast<std::vector<float> *>(data);
                        values.resize(ggml_nelements(tensor));
                        ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
                    }
                    return true;
                };
                Session session(runtime.get(), tokens.size() - 1, threads, false, 0, false, +capture, &normalized);
                write_json({{"rows", session.teacher_rows(
                    {tokens.begin(), tokens.end() - 1}, positions, vocabulary, normalized)}});
                continue;
            }
            const auto & limit = request.at("budget");
            require(limit.is_number_integer() && limit >= 1 && limit <= INT32_MAX,
                    "invalid generation budget");
            const int requested = limit.get<int>();
            stream = request.value("stream", false);
            reference = offline_probe && request.value("reference", false);
            omit_initial_prefix = offline_probe && request.value("omit_initial_prefix", false);
            require(!omit_initial_prefix || (!reference && !stream), "initial prefix ablation is offline only");
            framed = request.value("framed", false);
            stop_at_text_end = request.value("stop_at_text_end", !framed);
            temperature = request.at("temperature").get<float>();
            top_p = request.at("top_p").get<float>();
            seed = request.at("seed").get<uint32_t>();
            require(temperature >= 0 && temperature <= 2 &&
                        top_p > 0 && top_p <= 1, "invalid generation settings");
            std::string text;
            if (portable && request.contains("messages")) {
                const auto messages = request.at("messages");
                require(messages.is_array() && !messages.empty() && messages.size() <= 512,
                        "invalid chat message count");
                std::vector<std::string> roles, bodies;
                for (const auto & message : messages) {
                    const auto role = message.at("role").get<std::string>();
                    require(role == "system" || role == "user" || role == "assistant", "invalid chat role");
                    roles.push_back(role);
                    bodies.push_back(message.at("content").get<std::string>());
                }
                std::vector<llama_chat_message> chat;
                for (size_t i=0;i<roles.size();++i) chat.push_back({roles[i].c_str(),bodies[i].c_str()});
                const auto * pattern = llama_model_chat_template(runtime.get(),nullptr);
                if (pattern) {
                    const int n = llama_chat_apply_template(pattern,chat.data(),chat.size(),true,nullptr,0);
                    require(n > 0 && n <= 4 * 1024 * 1024, "unsupported native chat template");
                    text.resize(n);
                    require(llama_chat_apply_template(pattern,chat.data(),chat.size(),true,text.data(),n)==n,
                            "could not render native chat template");
                } else {
                    for (size_t i=0;i<roles.size();++i) text += roles[i]+": "+bodies[i]+"\n";
                    text += "assistant: ";
                }
            } else {
                text = request.at("prompt").get<std::string>();
            }
            prompt = tokenize(runtime.get(), text, context_limit - 1);
            budget = std::min(requested, context_limit - static_cast<int>(prompt.size()));
            if (offline_probe && request.value("state_footprint", false)) {
                require(!stream, "state footprint is an offline diagnostic");
                write_json(runtime.probe_state_footprint(prompt, budget, threads, reference));
                continue;
            }
            if (offline_probe && request.value("embedding_logits", false)) {
                require(!stream, "embedding parity is an offline diagnostic");
                write_json(runtime.probe_embedding_logits(prompt, threads, request.value("layer_states", false)));
                continue;
            }
            if (offline_probe && request.value("local_start_logits", false)) {
                require(!stream, "local start parity is an offline diagnostic");
                write_json(runtime.probe_local_start_logits(prompt, threads));
                continue;
            }
            if (offline_probe && request.contains("study_continuation")) {
                const auto joined = tokenize(runtime.get(), request.at("prompt").get<std::string>() +
                    request.at("study_continuation").get<std::string>(), context_limit);
                const auto offset = request.value("study_offset", 0);
                require(!stream && offset >= 0 && joined.size() > prompt.size() + static_cast<size_t>(offset) &&
                            std::equal(prompt.begin(), prompt.end(), joined.begin()),
                        "invalid or retokenized study continuation");
                const auto target_index = prompt.size() + offset;
                prompt.assign(joined.begin(), joined.begin() + target_index);
                write_json(runtime.retrofit_study(prompt, joined[target_index], threads,
                                                  request.value("study_retention", false)));
                continue;
            }
            for (const auto & start : request.value("response_starts", std::vector<std::string>{})) {
                const int count = -llama_tokenize(vocab, start.data(), start.size(), nullptr, 0, false, true);
                require(count > 0, "invalid Inkling response prefix");
                std::vector<llama_token> ids(count);
                require(llama_tokenize(vocab, start.data(), start.size(), ids.data(), count, false, true) == count,
                        "could not tokenize the Inkling response prefix");
                starts.push_back(std::move(ids));
            }
        } catch (const std::exception &) {
            write_json({{"error", "Invalid generation settings or model context exceeded"}});
            continue;
        }
        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(nullptr, llama_sampler_free);
        if (temperature > 0) {
            sampler.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temperature));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(top_p, 1));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(seed));
        }
        TokenStream output;
        TokenObserver observe;
        if (stream) {
            write_json({{"accepted", true}});
            observe = [&](const std::vector<llama_token> & tokens) {
                return output.emit(detokenize(vocab, tokens, framed));
            };
        }
        try {
            const TextBoundary boundary = stop_at_text_end ? text_boundary : TextBoundary{};
            auto result = omit_initial_prefix
                ? runtime.probe_without_initial_prefix(prompt, budget, threads, sampler.get(), boundary, std::move(starts))
                : reference
                    ? full_context(runtime.get(), prompt, budget, threads, sampler.get(), boundary, observe, std::move(starts))
                    : runtime.generate(prompt, budget, threads, sampler.get(), boundary, observe, std::move(starts));
            if (framed) {
                result["text"] = detokenize(vocab, result.at("tokens").get<std::vector<llama_token>>(), true);
            }
            if (stream) {
                output.emit(result.at("text").get<std::string>(), true);
            }
            write_json(result);
        } catch (const std::exception & error) {
            std::cerr << "Inkling generation failed: " << error.what() << '\n';
            write_json({{"error", "Inkling generation failed"}, {"status", 502}});
        }
    }
}

static int worker_main(int argc, char ** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "check-portable") {
            llama_backend_init();
            check_portable(argv[2]);
            llama_backend_free();
        } else if (argc == 3 && std::string(argv[1]) == "tokenize-portable") {
            llama_backend_init();
            tokenize_portable(argv[2]);
            llama_backend_free();
        } else if (argc == 5 && std::string(argv[1]) == "calibrate-portable") {
            const std::string device = argv[4];
            require(device == "cpu" || device == "cuda", "invalid calibration device");
            llama_backend_init();
            calibrate_portable(argv[2], argument(argv[3], 1, 256), device == "cuda");
            llama_backend_free();
        } else if (argc == 5 && std::string(argv[1]) == "run-internal") {
            const std::string device = argv[4];
            require(device == "cpu" || device == "cuda", "invalid run device");
            llama_backend_init();
            run(receive_bundle_config(), argument(argv[2], 1, 4096),
                argument(argv[3], 1, 256), device == "cuda");
            llama_backend_free();
        } else if (argc == 5 && std::string(argv[1]) == "serve-internal") {
            const std::string device = argv[4];
            require(device == "cpu" || device == "cuda", "invalid worker device");
            llama_backend_init();
            worker(receive_bundle_config(), argument(argv[2], 1, 1048576),
                   argument(argv[3], 1, 256), device == "cuda");
            llama_backend_free();
        } else {
            std::cerr << "Use photon.py chat MODEL.photon to start inference.\n";
            return 2;
        }
    } catch (const std::exception & error) {
        std::cerr << "convert_unlock: " << error.what() << '\n';
        return 1;
    }
    return 0;
}

#ifdef _WIN32
int wmain(int argc, wchar_t ** argv) {
    std::vector<std::string> encoded;
    encoded.reserve(argc);
    for (int i = 0; i < argc; ++i) {
        encoded.push_back(fs::path(argv[i]).u8string());
    }
    std::vector<char *> args;
    args.reserve(argc);
    for (auto & value : encoded) {
        args.push_back(value.data());
    }
    return worker_main(argc, args.data());
}
#else
int main(int argc, char ** argv) {
    return worker_main(argc, argv);
}
#endif
