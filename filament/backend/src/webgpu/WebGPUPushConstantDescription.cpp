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

#include "WebGPUPushConstantDescription.h"

#include <utils/FixedCapacityVector.h>
#include <utils/Logger.h>
#include <utils/debug.h>

#include <webgpu/webgpu_cpp.h>

#include <algorithm>
#include <cstring>

// https://issues.chromium.org/issues/507581790
// Manual polyfill pending upstream fix.
#if defined(__EMSCRIPTEN__)
#include <emscripten/em_js.h>

EM_JS(void, wgpuRenderPassEncoderSetImmediates, (WGPURenderPassEncoder passEncoder,
                uint32_t offset, void const * data, size_t size), {
    const encoder = WebGPU.Internals.jsObjects[passEncoder];
    if (encoder && encoder.setImmediates) {
        const buffer = HEAPU8.slice(data, data + size);
        encoder.setImmediates(offset, buffer);
    }
})

EM_JS(int, filamentBrowserLacksImmediates, (), {
    return (typeof GPURenderPassEncoder !== 'undefined' &&
            !('setImmediates' in GPURenderPassEncoder.prototype)) ? 1 : 0;
})
#endif

namespace filament::backend {

WebGPUPushConstantDescription::WebGPUPushConstantDescription(Program const& program) {
    uint32_t offset = 0;

    // The range is laid out so that the vertex constants are defined as the first set of bytes,
    // followed by fragment and compute. This means we need to keep track of the offset for each
    // stage. We do the bookeeping in mDescriptions.
    for (auto stage: { ShaderStage::VERTEX, ShaderStage::FRAGMENT, ShaderStage::COMPUTE }) {
        auto const& constants = program.getPushConstants(stage);
        if (constants.empty()) {
            continue;
        }

        auto& description = mDescriptions[(uint8_t) stage];
        description.types.reserve(constants.size());
        std::for_each(constants.cbegin(), constants.cend(),
                [&description](Program::PushConstant t) { description.types.push_back(t.type); });

        uint32_t const constantsSize = (uint32_t) constants.size() * ENTRY_SIZE;
        description.offset = offset;
        offset += constantsSize;
    }
}

void WebGPUPushConstantDescription::setPushConstant(const wgpu::RenderPassEncoder& renderPassEncoder,
        ShaderStage stage, const uint8_t index, const PushConstantVariant value,
        WebGPUPassImmediates& passImmediates, WebGPUImmediatesFallback* fallback) {
    auto const& description = mDescriptions[(uint8_t) stage];
    UTILS_UNUSED_IN_RELEASE auto const& types = description.types;
    assert_invariant(
            index < types.size() && "Push constant index is out of bounds for current stage");
    uint32_t const offset = description.offset;

    uint32_t data = 0;
    if (std::holds_alternative<int32_t>(value)) {
        assert_invariant(types[index] == ConstantType::INT);
        int32_t v = std::get<int32_t>(value);
        std::memcpy(&data, &v, sizeof(data));
    } else if (std::holds_alternative<float>(value)) {
        assert_invariant(types[index] == ConstantType::FLOAT);
        float v = std::get<float>(value);
        std::memcpy(&data, &v, sizeof(data));
    } else if (std::holds_alternative<bool>(value)) {
        assert_invariant(types[index] == ConstantType::BOOL);
        data = std::get<bool>(value) ? 1 : 0;
    }

    uint32_t const byteOffset = offset + index * ENTRY_SIZE;
    if (!passImmediates.update(byteOffset, data)) {
        return;
    }
    if (fallback) {
        fallback->setImmediates(renderPassEncoder, byteOffset, &data, ENTRY_SIZE);
        return;
    }
#if defined(__EMSCRIPTEN__)
    wgpuRenderPassEncoderSetImmediates(renderPassEncoder.Get(), byteOffset, &data, ENTRY_SIZE);
#else
    renderPassEncoder.SetImmediates(byteOffset, &data, ENTRY_SIZE);
#endif
}

bool WebGPUPassImmediates::update(uint32_t const offset, uint32_t const value) noexcept {
    assert_invariant(offset % sizeof(uint32_t) == 0);
    uint32_t const word = offset / sizeof(uint32_t);
    if (word >= mValues.size()) {
        return true;
    }
    uint32_t const bit = 1u << word;
    if ((mSetMask & bit) && mValues[word] == value) {
        return false;
    }
    mValues[word] = value;
    mSetMask |= bit;
    return true;
}

bool WebGPUImmediatesFallback::isNeeded() noexcept {
#if defined(__EMSCRIPTEN__)
    static bool const needed = filamentBrowserLacksImmediates() != 0;
    return needed;
#else
    return false;
#endif
}

void WebGPUImmediatesFallback::initialize(wgpu::Device const& device,
        uint32_t const minUniformBufferOffsetAlignment) {
    mDevice = device;
    mQueue = device.GetQueue();
    mSlotStride = std::max(256u, minUniformBufferOffsetAlignment);
    wgpu::BindGroupLayoutEntry const entry{
        .binding = 0,
        .visibility = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment,
        .buffer = { .type = wgpu::BufferBindingType::Uniform, .hasDynamicOffset = true },
    };
    wgpu::BindGroupLayoutDescriptor const layoutDescriptor{
        .label = "immediates_fallback",
        .entryCount = 1,
        .entries = &entry,
    };
    mLayout = device.CreateBindGroupLayout(&layoutDescriptor);
    wgpu::BindGroupLayoutDescriptor const emptyDescriptor{ .label = "immediates_fallback_empty" };
    mEmptyLayout = device.CreateBindGroupLayout(&emptyDescriptor);
    grow();
}

void WebGPUImmediatesFallback::beginRenderPass() noexcept {
    mPassBlock.fill(0);
    mBoundSlot = NO_SLOT;
}

void WebGPUImmediatesFallback::setImmediates(wgpu::RenderPassEncoder const& encoder,
        uint32_t const offset, void const* data, size_t const size) {
    assert_invariant(mBindGroup);
    assert_invariant(offset % 4 == 0 && size % 4 == 0 && offset + size <= BLOCK_SIZE);
    std::memcpy(reinterpret_cast<uint8_t*>(mPassBlock.data()) + offset, data, size);
    uint32_t const slot = findOrAddSlot();
    if (slot != mBoundSlot) {
        uint32_t const dynamicOffset = slot * mSlotStride;
        encoder.SetBindGroup(BIND_GROUP_INDEX, mBindGroup, 1, &dynamicOffset);
        mBoundSlot = slot;
    }
}

size_t WebGPUImmediatesFallback::BlockHash::operator()(Block const& block) const noexcept {
    uint32_t hash = 2166136261u;
    for (uint32_t const word: block) {
        hash = (hash ^ word) * 16777619u;
    }
    return hash;
}

uint32_t WebGPUImmediatesFallback::findOrAddSlot() {
    if (mBoundSlot != NO_SLOT && mBlocks[mBoundSlot] == mPassBlock) {
        return mBoundSlot;
    }
    if (auto const found = mSlots.find(mPassBlock); found != mSlots.end()) {
        return found->second;
    }
    if (mBlocks.size() == mCapacity) {
        grow();
    }
    uint32_t const slot = static_cast<uint32_t>(mBlocks.size());
    mBlocks.push_back(mPassBlock);
    mSlots.emplace(mPassBlock, slot);
    mQueue.WriteBuffer(mBuffer, uint64_t(slot) * mSlotStride, mPassBlock.data(), BLOCK_SIZE);
    return slot;
}

// The previous buffer stays alive for as long as recorded or in-flight commands use its bind
// group; it is only released, never destroyed.
void WebGPUImmediatesFallback::grow() {
    mCapacity = mCapacity ? mCapacity * 2 : INITIAL_CAPACITY;
    wgpu::BufferDescriptor const bufferDescriptor{
        .label = "immediates_fallback",
        .usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst,
        .size = uint64_t(mCapacity) * mSlotStride,
    };
    mBuffer = mDevice.CreateBuffer(&bufferDescriptor);
    if (!mBlocks.empty()) {
        std::vector<uint8_t> contents(mBlocks.size() * mSlotStride);
        for (size_t slot = 0; slot < mBlocks.size(); ++slot) {
            std::memcpy(contents.data() + slot * mSlotStride, mBlocks[slot].data(), BLOCK_SIZE);
        }
        mQueue.WriteBuffer(mBuffer, 0, contents.data(), contents.size());
    }
    wgpu::BindGroupEntry const entry{
        .binding = 0,
        .buffer = mBuffer,
        .offset = 0,
        .size = BLOCK_SIZE,
    };
    wgpu::BindGroupDescriptor const bindGroupDescriptor{
        .label = "immediates_fallback",
        .layout = mLayout,
        .entryCount = 1,
        .entries = &entry,
    };
    mBindGroup = mDevice.CreateBindGroup(&bindGroupDescriptor);
    mBoundSlot = NO_SLOT;
}

} // namespace filament::backend
