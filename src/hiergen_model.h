#pragma once

// Learned PHOTON hierarchy. The encoder and local decoder share the original
// weights, while their KV states and their attention spans are independent.
class LearnedHierarchy {
public:
    LearnedHierarchy(const fs::path & path, int width, const json & description) : width(width) {
        std::ifstream file(path, std::ios::binary);
        require(bool(file), "could not open the learned PHOTON weights");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(header), "could not read learned PHOTON weights");
        const auto uint_value = [&](const char * name) {
            const auto key = gguf_find_key(header.get(), name);
            require(key >= 0 && gguf_get_kv_type(header.get(), key) == GGUF_TYPE_UINT32,
                    "invalid PHOTON integer metadata");
            return gguf_get_val_u32(header.get(), key);
        };
        const auto string_value = [&](const char * name) {
            const auto key = gguf_find_key(header.get(), name);
            require(key >= 0 && gguf_get_kv_type(header.get(), key) == GGUF_TYPE_STRING,
                    "invalid PHOTON string metadata");
            return std::string(gguf_get_val_str(header.get(), key));
        };
        chunk = uint_value("photon.chunk_size");
        prefix = uint_value("photon.prefix_tokens");
        rank = uint_value("photon.rank");
        prompt_tail = description.value("prompt_tail_tokens", 0);
        retrieval_tokens = description.value("retrieval_tokens", 0);
        tool_context_tokens = description.value("tool_context_tokens", 0);
        active_turn_tokens = description.value("active_turn_tokens", 0);
        require(retrieval_tokens >= 0 && retrieval_tokens <= 64 &&
                    tool_context_tokens >= 0 && tool_context_tokens <= 768 &&
                    active_turn_tokens >= 0 && active_turn_tokens <= 512,
                "invalid bounded PHOTON context support");
        if (prompt_tail != 0) {
            require(prompt_tail >= 1 && prompt_tail < chunk && uint_value("photon.prompt_tail_tokens") == static_cast<uint32_t>(prompt_tail),
                    "invalid learned PHOTON prompt alignment");
        }
        const auto sidecar_architecture = string_value("general.architecture");
        require((sidecar_architecture == "inkling2_photon" || sidecar_architecture == "photon_hiergen") &&
                    string_value("photon.source_sha256") == description.at("source_sha256") &&
                    uint_value("photon.training_steps") == description.at("training_steps") &&
                    uint_value("photon.training_steps") > 0 &&
                    chunk >= groups && chunk <= 2048 && chunk % groups == 0 &&
                    prefix >= 2 && prefix <= 32 && rank >= 1 && rank <= 256 &&
                    chunk == description.at("chunk_size") && prefix == description.at("prefix_tokens"),
                "learned PHOTON metadata does not match the manifest");
        const auto read = [&](const char * name, int columns, int rows = 1) {
            const auto index = gguf_find_tensor(header.get(), name);
            require(index >= 0 && gguf_get_tensor_type(header.get(), index) == GGML_TYPE_F32,
                    "missing learned PHOTON tensor");
            const auto * shape = gguf_get_tensor_ne(header.get(), index);
            require(shape[0] == columns && shape[1] == rows && shape[2] == 1 && shape[3] == 1,
                    "invalid learned PHOTON tensor shape");
            std::vector<float> values(static_cast<size_t>(columns) * rows);
            file.seekg(gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), index));
            require(bool(file.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float))) &&
                        std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }),
                    "invalid learned PHOTON tensor data");
            return values;
        };
        chunk_weights = read("photon.chunk_weights", chunk);
        chunk_down = read("photon.chunk_down", groups * width, rank);
        chunk_up = read("photon.chunk_up", rank, width);
        converter_down = read("photon.converter_down", width, rank);
        converter_up = read("photon.converter_up", rank, prefix * width);
        converter_gate = read("photon.converter_gate", width, prefix);
        converter_bias = read("photon.converter_bias", width, prefix);
        if (gguf_find_tensor(header.get(), "photon.salience") >= 0) {
            salience = read("photon.salience", width);
        }
        scale = read("photon.embedding_rms", 1).front();
        require(scale > 0 &&
                    std::abs(std::accumulate(chunk_weights.begin(), chunk_weights.end(), 0.0) - 1.0) < 1e-4 &&
                    std::all_of(chunk_weights.begin(), chunk_weights.end(), [](float value) { return value >= 0; }),
                "invalid learned PHOTON chunk normalization");
    }

    std::vector<float> summarize(Weights & weights, const llama_token * tokens, int count) const {
        require(count > 0 && count <= chunk, "invalid learned PHOTON input chunk");
        const int pad = chunk - count;
        const int group_size = chunk / groups;
        std::vector<float> pooled(groups * width, 0.0f);
        std::vector<std::vector<float>> rows;
        std::vector<float> logits;
        rows.reserve(count);
        logits.reserve(count);
        for (int i = 0; i < count; ++i) {
            // block_predictions() trains the chunker on Inkling2LoopNormedEmbedding outputs.
            rows.push_back(weights.normalized_embedding(tokens[i]));
            const auto & row = rows.back();
            float * group = pooled.data() + ((pad + i) / group_size) * width;
            for (int j = 0; j < width; ++j) {
                group[j] += row[j] / group_size;
            }
            const float score = salience.empty() ? 0.0f :
                std::inner_product(salience.begin(), salience.end(), row.begin(), 0.0f) /
                    (scale * std::sqrt(static_cast<float>(width)));
            logits.push_back(std::log(std::max(chunk_weights[pad + i], 1.0e-20f)) + score);
        }
        const float maximum = *std::max_element(logits.begin(), logits.end());
        std::vector<float> mean(width, 0.0f);
        float sum = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float weight = std::exp(logits[i] - maximum);
            sum += weight;
            for (int j = 0; j < width; ++j) {
                mean[j] += rows[i][j] * weight;
            }
        }
        const auto delta = multiply(chunk_up, multiply(chunk_down, pooled));
        for (int i = 0; i < width; ++i) {
            mean[i] = mean[i] / sum + delta[i];
        }
        return normalize(std::move(mean), scale);
    }

    std::vector<std::vector<float>> condition(std::vector<float> parent) const {
        parent = normalize(std::move(parent), 1.0f);
        const auto expanded = multiply(converter_up, multiply(converter_down, parent));
        std::vector<std::vector<float>> rows(prefix, std::vector<float>(width));
        for (int i = 0; i < prefix; ++i) {
            for (int j = 0; j < width; ++j) {
                const int k = i * width + j;
                rows[i][j] = scale * (parent[j] * converter_gate[k] + expanded[k] + converter_bias[k]);
            }
        }
        return rows;
    }

    int chunk = 0;
    int prefix = 0;
    int prompt_tail = 0;
    int retrieval_tokens = 0;
    int tool_context_tokens = 0;
    int active_turn_tokens = 0;

private:
    static std::vector<float> multiply(const std::vector<float> & matrix, const std::vector<float> & input) {
        std::vector<float> output(matrix.size() / input.size());
        for (size_t i = 0; i < output.size(); ++i) {
            output[i] = std::inner_product(input.begin(), input.end(), matrix.begin() + i * input.size(), 0.0f);
        }
        return output;
    }

    static std::vector<float> normalize(std::vector<float> row, float scale) {
        const float factor = scale / std::max(rms(row), 1.0e-6f);
        for (float & value : row) {
            value *= factor;
        }
        return row;
    }

    static constexpr int groups = 4;
    int width;
    int rank = 0;
    float scale = 0.0f;
    std::vector<float> chunk_weights, chunk_down, chunk_up, salience;
    std::vector<float> converter_down, converter_up, converter_gate, converter_bias;
};

// Tool schemas belong to the control plane. When explicitly enabled, keep
// the declaration as a small fixed prefix so the locally decoded tool call
// is conditioned on its exact name and argument schema.
static std::vector<llama_token> photon_tool_prefix(const llama_vocab * vocab,
                                                   const std::vector<llama_token> & prompt,
                                                   int archived, int limit) {
    if (archived == 0 || limit == 0) {
        return {};
    }
    constexpr std::string_view declaration = "<|message_system|>tool_declare<|content_xml|>";
    constexpr std::string_view end = "<|end_message|>";
    llama_token start[16], stop;
    const int count = llama_tokenize(vocab, declaration.data(), declaration.size(), start, 16, false, true);
    if (count <= 0 || llama_tokenize(vocab, end.data(), end.size(), &stop, 1, false, true) != 1) {
        return {};
    }
    const auto header_end = prompt.begin() + std::min(archived, count + 2);
    const auto first = std::search(prompt.begin(), header_end, start, start + count);
    if (first == header_end) {
        return {};
    }
    const auto maximum = std::min(prompt.begin() + archived, first + std::min(limit, archived - int(first - prompt.begin())));
    if (maximum - first <= count) {
        return {};
    }
    const auto last = std::find(first + count, maximum, stop);
    return last == maximum ? std::vector<llama_token>{} : std::vector<llama_token>(first, last + 1);
}

struct PhotonTurnState {
    int tail;
    std::vector<llama_token> prefix;
};

// Preserve the active request and latest complete call/result pair when they
// would otherwise be cut by compression. These are original framed tokens,
// with a hard budget. The volatile tool result itself is never fabricated.
static PhotonTurnState photon_turn_state(const llama_vocab * vocab, const std::vector<llama_token> & prompt,
                                          int tail, int chunk, int limit) {
    PhotonTurnState result{tail, {}};
    const int length = static_cast<int>(prompt.size());
    if (limit == 0 || length <= chunk) {
        return result;
    }
    const auto boundary = [&](std::string_view text) {
        llama_token token = LLAMA_TOKEN_NULL;
        if (llama_tokenize(vocab, text.data(), text.size(), &token, 1, false, true) != 1) {
            return LLAMA_TOKEN_NULL;
        }
        return token;
    };
    const auto user = boundary("<|message_user|>");
    const auto model = boundary("<|message_model|>");
    const auto tool = boundary("<|message_tool|>");
    const auto end = boundary("<|end_message|>");
    const auto user_it = std::find(prompt.rbegin(), prompt.rend(), user);
    if (user_it == prompt.rend()) {
        return result;
    }
    const auto request_first = user_it.base() - 1;
    const auto result_it = std::find(prompt.rbegin(), user_it, tool);
    if (result_it == user_it) {
        // Keep the whole latest request when it fits a short local tail.
        const int from_request = static_cast<int>(prompt.end() - request_first);
        if (from_request <= chunk / 2) {
            result.tail = std::max(tail, from_request);
        }
        return result;
    }
    const auto tool_first = result_it.base() - 1;
    const auto call_it = std::find(std::make_reverse_iterator(tool_first),
                                   std::make_reverse_iterator(request_first), model);
    const auto call_first = call_it == std::make_reverse_iterator(request_first) ? tool_first : call_it.base() - 1;
    const auto tool_end = std::find(tool_first, prompt.end(), end);
    if (tool_end == prompt.end()) {
        return result;
    }
    const int from_call = static_cast<int>(prompt.end() - call_first);
    if (from_call <= chunk / 2) {
        result.tail = from_call;
    }
    const auto archive_end = prompt.end() - result.tail;
    const auto request_end = std::find(request_first, tool_first, end);
    if (request_end != tool_first && request_end < archive_end && request_end + 1 - request_first <= limit / 2) {
        result.prefix.insert(result.prefix.end(), request_first, request_end + 1);
    }
    if (call_first < archive_end && tool_end < archive_end &&
            tool_end + 1 - call_first <= limit - static_cast<int>(result.prefix.size())) {
        result.prefix.insert(result.prefix.end(), call_first, tool_end + 1);
    }
    return result;
}

static json hiergen(const LearnedHierarchy & hierarchy, Weights & weights, llama_model * model,
                    const std::vector<llama_token> & prompt, int budget, int threads,
                    llama_sampler * sampler, const TextBoundary & boundary,
                    const TokenObserver & observe, ResponseStarts starts,
                    const std::vector<llama_token> * teacher = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const int chunk = hierarchy.chunk;
    const int length = static_cast<int>(prompt.size());
    const auto * vocab = llama_model_get_vocab(model);
    const int ordinary_tail = hierarchy.prompt_tail > 0 ? (length < chunk ? length : hierarchy.prompt_tail)
                                                         : length % chunk;
    const auto tools = photon_tool_prefix(vocab, prompt, length - ordinary_tail, hierarchy.tool_context_tokens);
    const auto turn = photon_turn_state(vocab, prompt, ordinary_tail, chunk,
                                        tools.empty() ? 0 : hierarchy.active_turn_tokens);
    const int tail = turn.tail;
    const int archive = length - tail;
    const int partial = archive % chunk;
    const int complete = (archive + chunk - 1) / chunk;
    // A short prompt can enter compressed mode while the answer is being written.
    // Its first archived block then has the same alignment as a fresh prefill.
    const int transition_tail = complete == 0 && tail + budget >= chunk ? hierarchy.prompt_tail : 0;
    const int rolling_tail = tools.empty() ? hierarchy.prompt_tail : 0;
    Session coarse(model, std::max(1, complete + (tail + budget + transition_tail) / chunk), threads);
    const int legacy_bound = chunk + hierarchy.prefix + hierarchy.retrieval_tokens
                             + hierarchy.tool_context_tokens + hierarchy.active_turn_tokens;
    const int bound = std::max(legacy_bound, chunk + rolling_tail + hierarchy.prefix +
                                          rolling_tail + 4 * hierarchy.retrieval_tokens);
    Session local(model, bound, threads, false);
    const auto before_prefill = Clock::now();
    ResponsePrefix response(std::move(starts));
    PromptRecall recall(vocab, prompt, tools.empty() ? hierarchy.retrieval_tokens : 0);
    const int instruction_start = rolling_tail ? recall.last_instruction_start(rolling_tail) : length;
    int archived = archive;
    int copied = 0;
    // The token segments after the parent prefix go to the local session in one append, together with the
    // current tokens the caller adds: every append is a full pass over the expert weights.
    std::vector<llama_token> pending;
    const auto apply_parent = [&](bool rollover) {
        local.reset();
        if (!tools.empty()) {
            local.append(tools.data(), tools.size());
        }
        local.prefill_latents(hierarchy.condition(coarse.hidden()), true, false);
        pending.assign(turn.prefix.begin(), turn.prefix.end());
        const int search_end = rollover ? std::min(archived,instruction_start) : archived;
        const auto recovered = recall.retrieve_records(search_end);
        pending.insert(pending.end(), recovered.begin(), recovered.end());
        if (rollover && archived > instruction_start) {
            pending.insert(pending.end(), prompt.begin() + instruction_start, prompt.begin() + archived);
        }
        copied = std::max(copied, static_cast<int>(recovered.size()));
    };
    const auto append_pending = [&](const std::vector<llama_token> & tail) {
        pending.insert(pending.end(), tail.begin(), tail.end());
        if (!pending.empty()) {
            local.append(pending.data(), pending.size());
        }
        pending.clear();
    };

    // The chunk summaries are independent: compute them on several threads, then feed the coarse session
    // in the same batches and order as one by one.
    std::vector<std::vector<float>> summaries(complete);
    std::vector<int> starts_at(complete + 1, 0);
    for (int i = 0; i < complete; ++i) {
        starts_at[i + 1] = starts_at[i] + ((i == 0 && partial) ? partial : chunk);
    }
    const auto summarize_range = [&](int first, int step) {
        for (int i = first; i < complete; i += step) {
            summaries[i] = hierarchy.summarize(weights, prompt.data() + starts_at[i], starts_at[i + 1] - starts_at[i]);
        }
    };
    // PHOTON_SUMMARY_THREADS overrides the thread count; 1 summarizes on the calling thread only
    const char * threads_env = std::getenv("PHOTON_SUMMARY_THREADS");
    const int n_threads = threads_env ? std::atoi(threads_env)
                                    : static_cast<int>(std::thread::hardware_concurrency());
    const int workers = weights.prepare_parallel() ? std::min<int>(complete, std::clamp<int>(n_threads, 1, 16)) : 1;
    if (workers > 1) {
        std::vector<std::thread> pool;
        for (int t = 1; t < workers; ++t) {
            pool.emplace_back(summarize_range, t, workers);
        }
        summarize_range(0, workers);
        for (auto & thread : pool) {
            thread.join();
        }
    } else {
        summarize_range(0, 1);
    }
    std::vector<std::vector<float>> latents;
    constexpr int prefill_batch = 128;
    for (int i = 0; i < complete; ++i) {
        latents.push_back(std::move(summaries[i]));
        if (i + 1 == complete || latents.size() == prefill_batch) {
            coarse.prefill_latents(latents, i + 1 == complete);
            latents.clear();
        }
    }
    if (complete > 0) {
        apply_parent(false);
    }
    // The first chunk has no preceding context. It starts directly from the
    // original token embeddings. Later chunks receive only P(prefix) and
    // their own tokens, including during generation.
    std::vector<llama_token> current(prompt.begin() + archive, prompt.end());
    append_pending(current);
    local.synchronize();
    const auto prefilled = Clock::now();
    std::vector<llama_token> tokens;
    bool in_text = true;
    bool stopped = false;
    double teacher_nll = 0;
    int local_peak = local.position;
    auto sampled_first = started, sampled_last = started;
    for (int i = 0; i < budget; ++i) {
        const auto vocabulary = llama_vocab_n_tokens(vocab);
        llama_token token;
        if (teacher) {
            token = teacher->at(i);
            const auto logits = local.logits(vocabulary);
            require(token >= 0 && token < vocabulary, "invalid teacher token");
            const double peak = *std::max_element(logits.begin(), logits.end());
            const double mass = std::accumulate(logits.begin(), logits.end(), 0.0,
                [peak](double sum, float logit) { return sum + std::exp(double(logit) - peak); });
            teacher_nll += peak + std::log(mass) - logits[token];
        } else {
            token = response.sample(local, sampler, vocabulary);
        }
        sampled_last = Clock::now();
        if (!i) {
            sampled_first = sampled_last;
        }
        tokens.push_back(token);
        if (!teacher && (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens)))) {
            stopped = true;
            break;
        }
        if (i + 1 == budget) {
            break;
        }
        current.push_back(token);
        const bool first_transition = coarse.position == 0;
        const int threshold = chunk + (first_transition ? 0 : rolling_tail);
        if (static_cast<int>(current.size()) == threshold) {
            const int consumed = first_transition ? chunk - transition_tail : chunk;
            coarse.step(hierarchy.summarize(weights, current.data(), consumed));
            current.erase(current.begin(), current.begin() + consumed);
            archived = std::min(length, archived + consumed);
            apply_parent(true);
            append_pending(current);
        } else {
            local.step(token);
        }
        local_peak = std::max(local_peak, static_cast<int>(local.position));
    }
    require(local_peak <= bound, "PHOTON local span exceeded its configured bound");
    json result = {{"mode", "hiergen"}, {"tokens", tokens}, {"text", detokenize(vocab, tokens)},
            {"prompt_tokens", prompt.size()}, {"stopped", stopped}, {"prefill_chunks", complete},
            {"prefill_seconds", std::chrono::duration<double>(prefilled - before_prefill).count()},
            {"first_seconds", std::chrono::duration<double>(sampled_first - started).count()},
            {"decode_seconds", std::chrono::duration<double>(sampled_last - sampled_first).count()},
            {"total_seconds", std::chrono::duration<double>(Clock::now() - started).count()},
            {"global_positions", coarse.position}, {"max_local_positions", local_peak},
            {"copied_archive_tokens", copied}, {"tool_context_tokens", tools.size()},
            {"active_turn_tokens", turn.prefix.size()}};
    if (teacher) result["teacher_nll"] = teacher_nll;
    return result;
}
