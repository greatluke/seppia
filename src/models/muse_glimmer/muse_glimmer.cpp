#include "models/muse_glimmer/internal.h"

#include "models/common/registry.h"
#include "models/muse_glimmer/probe.h"

#include <memory>
#include <utility>

namespace seppia::models::muse_glimmer {
namespace {

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<MuseGlimmerRuntime>(cfg, std::move(edit_plan));
}

}  // namespace

void register_family() { register_factory(ArchFamily::muse_glimmer, &make_runtime); }

}  // namespace seppia::models::muse_glimmer
