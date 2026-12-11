/*
 * Copyright (C) 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef TNT_FILAMENT_BACKEND_WEBGPUPUSHCONSTANTDESCRIPTION_H
#define TNT_FILAMENT_BACKEND_WEBGPUPUSHCONSTANTDESCRIPTION_H

#include <backend/DriverEnums.h>
#include <backend/Program.h>

#include <utils/FixedCapacityVector.h>

#include <webgpu/webgpu_cpp.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace filament::backend {

/**
 * The immediates set so far in the current render pass. An immediate keeps its value for the rest
 * of the pass, across pipeline changes, so setting it again to the same value can be skipped.
 */
class WebGPUPassImmediates {
public:
    void reset() noexcept { mSetMask = 0; }

    // Records the 4-byte value at offset. Returns false if the pass already has that value there.
    bool update(uint32_t offset, uint32_t value) noexcept;

private:
    std::array<uint32_t, 16> mValues{};
    uint32_t mSetMask = 0; // bit i is set once mValues[i] holds the value at offset 4 * i
};

/**
 * Emulates WebGPU immediates, which carry Filament's push constants, where the browser has none
 * (WebKit in Safari 26.x; WebKit main gained them with bug 333335).
 *
 * WebGPUProgram rewrites a shader's `var<immediate>` block as a uniform at
 * @group(BIND_GROUP_INDEX) @binding(0), and the pipelines of such programs get getLayout() at that
 * index. Each distinct immediates block gets its own slot in a uniform buffer, written once with
 * Queue::WriteBuffer when the block is first seen, and a draw binds its slot with a dynamic offset.
 * Filament's only push constant is a primitive's morph target buffer offset, so the number of slots
 * follows the number of distinct offsets, not the number of draws, and nothing is uploaded per
 * frame. The buffer doubles when it is full. A slot is never rewritten, so no submit or fence
 * ordering is involved.
 */
class WebGPUImmediatesFallback {
public:
    static constexpr uint32_t BIND_GROUP_INDEX = 3;

    // True in a browser without immediates. Always false outside Emscripten.
    static bool isNeeded() noexcept;

    void initialize(wgpu::Device const& device, uint32_t minUniformBufferOffsetAlignment);

    wgpu::BindGroupLayout const& getLayout() const noexcept { return mLayout; }

    // Fills unused bind group indices below BIND_GROUP_INDEX in a pipeline layout.
    wgpu::BindGroupLayout const& getEmptyLayout() const noexcept { return mEmptyLayout; }

    // Immediates and bind groups do not carry over from one render pass to the next.
    void beginRenderPass() noexcept;

    // Same contract as wgpu::RenderPassEncoder::SetImmediates.
    void setImmediates(wgpu::RenderPassEncoder const& encoder, uint32_t offset, void const* data,
            size_t size);

private:
    static constexpr uint32_t BLOCK_SIZE = 64;
    static constexpr uint32_t INITIAL_CAPACITY = 16;
    static constexpr uint32_t NO_SLOT = UINT32_MAX;
    using Block = std::array<uint32_t, BLOCK_SIZE / sizeof(uint32_t)>;
    struct BlockHash {
        size_t operator()(Block const& block) const noexcept;
    };

    uint32_t findOrAddSlot();
    void grow();

    wgpu::Device mDevice = nullptr;
    wgpu::Queue mQueue = nullptr;
    wgpu::BindGroupLayout mLayout = nullptr;
    wgpu::BindGroupLayout mEmptyLayout = nullptr;
    wgpu::Buffer mBuffer = nullptr;
    wgpu::BindGroup mBindGroup = nullptr;
    uint32_t mSlotStride = 256;
    uint32_t mCapacity = 0;
    std::vector<Block> mBlocks; // contents of each slot, to refill the buffer when it grows
    std::unordered_map<Block, uint32_t, BlockHash> mSlots;
    Block mPassBlock{};         // the immediates set so far in the current render pass
    uint32_t mBoundSlot = NO_SLOT;
};

class WebGPUPushConstantDescription {
public:
    explicit WebGPUPushConstantDescription(Program const& program);

    // Skips a value the pass already has (see WebGPUPassImmediates). With a fallback, the value
    // goes to it instead of the browser's immediates.
    void setPushConstant(const wgpu::RenderPassEncoder& renderPassEncoder, ShaderStage stage,
            uint8_t index, PushConstantVariant value, WebGPUPassImmediates& passImmediates,
            WebGPUImmediatesFallback* fallback);

private:
    static constexpr uint32_t ENTRY_SIZE = sizeof(uint32_t);

    struct ConstantDescription {
        uint32_t offset = 0;
        utils::FixedCapacityVector<ConstantType> types;
    };

    ConstantDescription mDescriptions[Program::SHADER_TYPE_COUNT];
};

} // namespace filament::backend

#endif // TNT_FILAMENT_BACKEND_WEBGPUPUSHCONSTANTDESCRIPTION_H
