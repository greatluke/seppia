#include "models/muse_glimmer/internal.h"

#include "models/common/dflash2.h"
#include "models/common/registry.h"
#include "models/muse_glimmer/ops.h"
#include "models/muse_glimmer/probe.h"

#include <memory>
#include <utility>

namespace seppia::models::muse_glimmer {
namespace {

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<MuseGlimmerRuntime>(cfg, std::move(edit_plan));
}

}  // namespace

draft::SharedWeights MuseGlimmerRuntime::shared_drafter_weights() const noexcept {
    if (weights_ == nullptr) return {};
    return make_shared_weights(weights_->embed.table, weights_->head.w, model_.vocab_size,
                               k_image_token_id);
}

draft::Kind MuseGlimmerRuntime::drafter_kind_for_path(
    const std::filesystem::path& path) const {
    return dflash2::is_dflash2_checkpoint(path) ? draft::Kind::dflash2 : draft::Kind::none;
}

void register_family() { register_factory(ArchFamily::muse_glimmer, &make_runtime); }

}  // namespace seppia::models::muse_glimmer
