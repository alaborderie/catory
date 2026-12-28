#!/usr/bin/env python3
"""Isolated Vulkan compute FP64 prototype of the phase 5 T3 operator P K x.

No third-party Python package is used: the Vulkan C API is loaded through
ctypes from libvulkan.so.1 and the GLSL compute shader is compiled separately
with glslc.  The process strictly requires an AMD Radeon RX 6900 XT RADV device
(vendor 0x1002, device 0x73bf) exposing shaderFloat64; llvmpipe and every other
device are refused explicitly.  Heavy runs are locked by the caller, not here,
so there is no nested flock.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

MAX_NY = 128
MAX_DOFS = 70000
MAX_APPS = 1000000
VECTOR_BYTES_PER_DOF = 64
VECTOR_BYTES_SLACK = 64

VENDOR_AMD = 0x1002
DEVICE_RX6900XT = 0x73BF

VK_SUCCESS = 0
VK_INCOMPLETE = 5
VK_QUEUE_COMPUTE_BIT = 0x00000002
VK_PIPELINE_STAGE_HOST_BIT = 0x00004000
VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT = 0x00000001
VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800
VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT = 0x00002000
VK_ACCESS_HOST_WRITE_BIT = 0x00004000
VK_ACCESS_SHADER_READ_BIT = 0x00000020
VK_ACCESS_SHADER_WRITE_BIT = 0x00000040
VK_ACCESS_HOST_READ_BIT = 0x00002000
VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020
VK_SHARING_MODE_EXCLUSIVE = 0
VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002
VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004
VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001
VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7
VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020
VK_PIPELINE_BIND_POINT_COMPUTE = 1
VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0
VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001
VK_QUERY_TYPE_TIMESTAMP = 2
VK_QUERY_RESULT_64_BIT = 0x00000001
VK_QUERY_RESULT_WAIT_BIT = 0x00000002
VK_QUEUE_FAMILY_IGNORED = 0xFFFFFFFF
VK_MAX_PHYSICAL_DEVICE_NAME_SIZE = 256
VK_MAX_MEMORY_TYPES = 32
VK_MAX_MEMORY_HEAPS = 16
VK_UUID_SIZE = 16
WORKGROUP_SIZE = 128

S_TYPE_APPLICATION_INFO = 0
S_TYPE_INSTANCE_CREATE_INFO = 1
S_TYPE_DEVICE_QUEUE_CREATE_INFO = 2
S_TYPE_DEVICE_CREATE_INFO = 3
S_TYPE_MEMORY_ALLOCATE_INFO = 5
S_TYPE_FENCE_CREATE_INFO = 8
S_TYPE_QUERY_POOL_CREATE_INFO = 11
S_TYPE_BUFFER_CREATE_INFO = 12
S_TYPE_SHADER_MODULE_CREATE_INFO = 16
S_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18
S_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29
S_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30
S_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32
S_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33
S_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34
S_TYPE_WRITE_DESCRIPTOR_SET = 35
S_TYPE_COMMAND_POOL_CREATE_INFO = 39
S_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40
S_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42
S_TYPE_BUFFER_MEMORY_BARRIER = 44
S_TYPE_MEMORY_BARRIER = 46
S_TYPE_SUBMIT_INFO = 4
S_TYPE_MAPPED_MEMORY_RANGE = 6
VK_WHOLE_SIZE = 0xFFFFFFFFFFFFFFFF


class VulkanError(RuntimeError):
    """Unavailable required GPU, unsupported feature/limit or Vulkan failure."""


class GPUUnavailable(VulkanError):
    """The required AMD Radeon RX 6900 XT RADV FP64 device is absent."""


U32 = ctypes.c_uint32
I32 = ctypes.c_int32
U64 = ctypes.c_uint64
F32 = ctypes.c_float
Bool32 = ctypes.c_uint32
Handle = ctypes.c_void_p


class VkApplicationInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("pApplicationName", ctypes.c_char_p),
        ("applicationVersion", U32), ("pEngineName", ctypes.c_char_p),
        ("engineVersion", U32), ("apiVersion", U32),
    ]


class VkInstanceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("pApplicationInfo", ctypes.POINTER(VkApplicationInfo)),
        ("enabledLayerCount", U32), ("ppEnabledLayerNames", ctypes.c_void_p),
        ("enabledExtensionCount", U32), ("ppEnabledExtensionNames", ctypes.c_void_p),
    ]


class VkDeviceQueueCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("queueFamilyIndex", U32), ("queueCount", U32),
        ("pQueuePriorities", ctypes.POINTER(F32)),
    ]


class VkPhysicalDeviceFeatures(ctypes.Structure):
    _fields_ = [(name, Bool32) for name in (
        "robustBufferAccess", "fullDrawIndexUint32", "imageCubeArray",
        "independentBlend", "geometryShader", "tessellationShader",
        "sampleRateShading", "dualSrcBlend", "logicOp", "multiDrawIndirect",
        "drawIndirectFirstInstance", "depthClamp", "depthBiasClamp",
        "fillModeNonSolid", "depthBounds", "wideLines", "largePoints",
        "alphaToOne", "multiViewport", "samplerAnisotropy",
        "textureCompressionETC2", "textureCompressionASTC_LDR",
        "textureCompressionBC", "occlusionQueryPrecise",
        "pipelineStatisticsQuery", "vertexPipelineStoresAndAtomics",
        "fragmentStoresAndAtomics", "shaderTessellationAndGeometryPointSize",
        "shaderImageGatherExtended", "shaderStorageImageExtendedFormats",
        "shaderStorageImageMultisample", "shaderStorageImageReadWithoutFormat",
        "shaderStorageImageWriteWithoutFormat",
        "shaderUniformBufferArrayDynamicIndexing",
        "shaderSampledImageArrayDynamicIndexing",
        "shaderStorageBufferArrayDynamicIndexing",
        "shaderStorageImageArrayDynamicIndexing", "shaderClipDistance",
        "shaderCullDistance", "shaderFloat64", "shaderInt64", "shaderInt16",
        "shaderResourceResidency", "shaderResourceMinLod", "sparseBinding",
        "sparseResidencyBuffer", "sparseResidencyImage2D",
        "sparseResidencyImage3D", "sparseResidency2Samples",
        "sparseResidency4Samples", "sparseResidency8Samples",
        "sparseResidency16Samples", "sparseResidencyAliased",
        "variableMultisampleRate", "inheritedQueries",
    )]


class VkDeviceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("queueCreateInfoCount", U32),
        ("pQueueCreateInfos", ctypes.POINTER(VkDeviceQueueCreateInfo)),
        ("enabledLayerCount", U32), ("ppEnabledLayerNames", ctypes.c_void_p),
        ("enabledExtensionCount", U32), ("ppEnabledExtensionNames", ctypes.c_void_p),
        ("pEnabledFeatures", ctypes.POINTER(VkPhysicalDeviceFeatures)),
    ]


class VkPhysicalDeviceLimits(ctypes.Structure):
    _fields_ = [
        ("maxImageDimension1D", U32), ("maxImageDimension2D", U32),
        ("maxImageDimension3D", U32), ("maxImageDimensionCube", U32),
        ("maxImageArrayLayers", U32), ("maxTexelBufferElements", U32),
        ("maxUniformBufferRange", U32), ("maxStorageBufferRange", U32),
        ("maxPushConstantsSize", U32), ("maxMemoryAllocationCount", U32),
        ("maxSamplerAllocationCount", U32),
        ("bufferImageGranularity", U64), ("sparseAddressSpaceSize", U64),
        ("maxBoundDescriptorSets", U32),
        ("maxPerStageDescriptorSamplers", U32),
        ("maxPerStageDescriptorUniformBuffers", U32),
        ("maxPerStageDescriptorStorageBuffers", U32),
        ("maxPerStageDescriptorSampledImages", U32),
        ("maxPerStageDescriptorStorageImages", U32),
        ("maxPerStageDescriptorInputAttachments", U32),
        ("maxPerStageResources", U32),
        ("maxDescriptorSetSamplers", U32),
        ("maxDescriptorSetUniformBuffers", U32),
        ("maxDescriptorSetUniformBuffersDynamic", U32),
        ("maxDescriptorSetStorageBuffers", U32),
        ("maxDescriptorSetStorageBuffersDynamic", U32),
        ("maxDescriptorSetSampledImages", U32),
        ("maxDescriptorSetStorageImages", U32),
        ("maxDescriptorSetInputAttachments", U32),
        ("maxVertexInputAttributes", U32), ("maxVertexInputBindings", U32),
        ("maxVertexInputAttributeOffset", U32),
        ("maxVertexInputBindingStride", U32),
        ("maxVertexOutputComponents", U32),
        ("maxTessellationGenerationLevel", U32),
        ("maxTessellationPatchSize", U32),
        ("maxTessellationControlPerVertexInputComponents", U32),
        ("maxTessellationControlPerVertexOutputComponents", U32),
        ("maxTessellationControlPerPatchOutputComponents", U32),
        ("maxTessellationControlTotalOutputComponents", U32),
        ("maxTessellationEvaluationInputComponents", U32),
        ("maxTessellationEvaluationOutputComponents", U32),
        ("maxGeometryShaderInvocations", U32),
        ("maxGeometryInputComponents", U32),
        ("maxGeometryOutputComponents", U32),
        ("maxGeometryOutputVertices", U32),
        ("maxGeometryTotalOutputComponents", U32),
        ("maxFragmentInputComponents", U32),
        ("maxFragmentOutputAttachments", U32),
        ("maxFragmentDualSrcAttachments", U32),
        ("maxFragmentCombinedOutputResources", U32),
        ("maxComputeSharedMemorySize", U32),
        ("maxComputeWorkGroupCount", U32 * 3),
        ("maxComputeWorkGroupInvocations", U32),
        ("maxComputeWorkGroupSize", U32 * 3),
        ("subPixelPrecisionBits", U32), ("subTexelPrecisionBits", U32),
        ("mipmapPrecisionBits", U32), ("maxDrawIndexedIndexValue", U32),
        ("maxDrawIndirectCount", U32), ("maxSamplerLodBias", F32),
        ("maxSamplerAnisotropy", F32), ("maxViewports", U32),
        ("maxViewportDimensions", U32 * 2),
        ("viewportBoundsRange", F32 * 2), ("viewportSubPixelBits", U32),
        ("minMemoryMapAlignment", ctypes.c_size_t),
        ("minTexelBufferOffsetAlignment", U64),
        ("minUniformBufferOffsetAlignment", U64),
        ("minStorageBufferOffsetAlignment", U64),
        ("minTexelOffset", I32), ("maxTexelOffset", U32),
        ("minTexelGatherOffset", I32), ("maxTexelGatherOffset", U32),
        ("minInterpolationOffset", F32), ("maxInterpolationOffset", F32),
        ("subPixelInterpolationOffsetBits", U32),
        ("maxFramebufferWidth", U32), ("maxFramebufferHeight", U32),
        ("maxFramebufferLayers", U32),
        ("framebufferColorSampleCounts", U32),
        ("framebufferDepthSampleCounts", U32),
        ("framebufferStencilSampleCounts", U32),
        ("framebufferNoAttachmentsSampleCounts", U32),
        ("maxColorAttachments", U32), ("sampledImageColorSampleCounts", U32),
        ("sampledImageIntegerSampleCounts", U32),
        ("sampledImageDepthSampleCounts", U32),
        ("sampledImageStencilSampleCounts", U32),
        ("storageImageSampleCounts", U32), ("maxSampleMaskWords", U32),
        ("timestampComputeAndGraphics", Bool32), ("timestampPeriod", F32),
        ("maxClipDistances", U32), ("maxCullDistances", U32),
        ("maxCombinedClipAndCullDistances", U32),
        ("discreteQueuePriorities", U32), ("pointSizeRange", F32 * 2),
        ("lineWidthRange", F32 * 2), ("pointSizeGranularity", F32),
        ("lineWidthGranularity", F32), ("strictLines", Bool32),
        ("standardSampleLocations", Bool32),
        ("optimalBufferCopyOffsetAlignment", U64),
        ("optimalBufferCopyRowPitchAlignment", U64),
        ("nonCoherentAtomSize", U64),
    ]


class VkPhysicalDeviceSparseProperties(ctypes.Structure):
    _fields_ = [(name, Bool32) for name in (
        "residencyStandard2DBlockShape",
        "residencyStandard2DMultisampleBlockShape",
        "residencyStandard3DBlockShape", "residencyAlignedMipSize",
        "residencyNonResidentStrict",
    )]


class VkPhysicalDeviceProperties(ctypes.Structure):
    _fields_ = [
        ("apiVersion", U32), ("driverVersion", U32), ("vendorID", U32),
        ("deviceID", U32), ("deviceType", I32),
        ("deviceName", ctypes.c_char * VK_MAX_PHYSICAL_DEVICE_NAME_SIZE),
        ("pipelineCacheUUID", ctypes.c_uint8 * VK_UUID_SIZE),
        ("limits", VkPhysicalDeviceLimits),
        ("sparseProperties", VkPhysicalDeviceSparseProperties),
    ]


class VkExtent3D(ctypes.Structure):
    _fields_ = [("width", U32), ("height", U32), ("depth", U32)]


class VkQueueFamilyProperties(ctypes.Structure):
    _fields_ = [
        ("queueFlags", U32), ("queueCount", U32),
        ("timestampValidBits", U32), ("minImageTransferGranularity", VkExtent3D),
    ]


class VkMemoryType(ctypes.Structure):
    _fields_ = [("propertyFlags", U32), ("heapIndex", U32)]


class VkMemoryHeap(ctypes.Structure):
    _fields_ = [("size", U64), ("flags", U32)]


class VkPhysicalDeviceMemoryProperties(ctypes.Structure):
    _fields_ = [
        ("memoryTypeCount", U32),
        ("memoryTypes", VkMemoryType * VK_MAX_MEMORY_TYPES),
        ("memoryHeapCount", U32),
        ("memoryHeaps", VkMemoryHeap * VK_MAX_MEMORY_HEAPS),
    ]


class VkShaderModuleCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("codeSize", ctypes.c_size_t), ("pCode", ctypes.POINTER(U32)),
    ]


class VkDescriptorSetLayoutBinding(ctypes.Structure):
    _fields_ = [
        ("binding", U32), ("descriptorType", I32), ("descriptorCount", U32),
        ("stageFlags", U32), ("pImmutableSamplers", ctypes.c_void_p),
    ]


class VkDescriptorSetLayoutCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("bindingCount", U32),
        ("pBindings", ctypes.POINTER(VkDescriptorSetLayoutBinding)),
    ]


class VkPushConstantRange(ctypes.Structure):
    _fields_ = [("stageFlags", U32), ("offset", U32), ("size", U32)]


class VkPipelineLayoutCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("setLayoutCount", U32),
        ("pSetLayouts", ctypes.POINTER(Handle)),
        ("pushConstantRangeCount", U32),
        ("pPushConstantRanges", ctypes.POINTER(VkPushConstantRange)),
    ]


class VkPipelineShaderStageCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("stage", I32), ("module", Handle),
        ("pName", ctypes.c_char_p), ("pSpecializationInfo", ctypes.c_void_p),
    ]


class VkComputePipelineCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("stage", VkPipelineShaderStageCreateInfo),
        ("layout", Handle), ("basePipelineHandle", Handle),
        ("basePipelineIndex", I32),
    ]


class VkDescriptorPoolSize(ctypes.Structure):
    _fields_ = [("type", I32), ("descriptorCount", U32)]


class VkDescriptorPoolCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("maxSets", U32), ("poolSizeCount", U32),
        ("pPoolSizes", ctypes.POINTER(VkDescriptorPoolSize)),
    ]


class VkDescriptorSetAllocateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("descriptorPool", Handle),
        ("descriptorSetCount", U32), ("pSetLayouts", ctypes.POINTER(Handle)),
    ]


class VkDescriptorBufferInfo(ctypes.Structure):
    _fields_ = [("buffer", Handle), ("offset", U64), ("range", U64)]


class VkWriteDescriptorSet(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("dstSet", Handle),
        ("dstBinding", U32), ("dstArrayElement", U32),
        ("descriptorCount", U32), ("descriptorType", I32),
        ("pImageInfo", ctypes.c_void_p),
        ("pBufferInfo", ctypes.POINTER(VkDescriptorBufferInfo)),
        ("pTexelBufferView", ctypes.c_void_p),
    ]


class VkBufferCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("size", U64), ("usage", U32), ("sharingMode", I32),
        ("queueFamilyIndexCount", U32), ("pQueueFamilyIndices", ctypes.c_void_p),
    ]


class VkMemoryRequirements(ctypes.Structure):
    _fields_ = [("size", U64), ("alignment", U64), ("memoryTypeBits", U32)]


class VkMemoryAllocateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p),
        ("allocationSize", U64), ("memoryTypeIndex", U32),
    ]


class VkCommandPoolCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("queueFamilyIndex", U32),
    ]


class VkCommandBufferAllocateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("commandPool", Handle),
        ("level", I32), ("commandBufferCount", U32),
    ]


class VkCommandBufferBeginInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("pInheritanceInfo", ctypes.c_void_p),
    ]


class VkMemoryBarrier(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p),
        ("srcAccessMask", U32), ("dstAccessMask", U32),
    ]


class VkBufferMemoryBarrier(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p),
        ("srcAccessMask", U32), ("dstAccessMask", U32),
        ("srcQueueFamilyIndex", U32), ("dstQueueFamilyIndex", U32),
        ("buffer", Handle), ("offset", U64), ("size", U64),
    ]


class VkSubmitInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p),
        ("waitSemaphoreCount", U32), ("pWaitSemaphores", ctypes.c_void_p),
        ("pWaitDstStageMask", ctypes.c_void_p),
        ("commandBufferCount", U32),
        ("pCommandBuffers", ctypes.POINTER(Handle)),
        ("signalSemaphoreCount", U32),
        ("pSignalSemaphores", ctypes.c_void_p),
    ]


class VkMappedMemoryRange(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p),
        ("memory", Handle), ("offset", U64), ("size", U64),
    ]


class VkQueryPoolCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", I32), ("pNext", ctypes.c_void_p), ("flags", U32),
        ("queryType", I32), ("queryCount", U32),
        ("pipelineStatistics", U32),
    ]


def _load_libvulkan():
    for name in ("libvulkan.so.1", "libvulkan.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise VulkanError("libvulkan.so.1 is not available")


def _bind(lib):
    h = ctypes.c_void_p
    p = ctypes.c_void_p
    u32 = ctypes.POINTER(U32)
    u64p = ctypes.POINTER(U64)

    def sig(name, restype, *argtypes):
        fn = getattr(lib, name)
        fn.restype = restype
        fn.argtypes = list(argtypes)
        return fn

    return {
        "vkCreateInstance": sig("vkCreateInstance", I32, p, p, ctypes.POINTER(h)),
        "vkDestroyInstance": sig("vkDestroyInstance", None, h, p),
        "vkEnumeratePhysicalDevices": sig(
            "vkEnumeratePhysicalDevices", I32, h, u32, ctypes.POINTER(h)),
        "vkGetPhysicalDeviceProperties": sig(
            "vkGetPhysicalDeviceProperties", None, h,
            ctypes.POINTER(VkPhysicalDeviceProperties)),
        "vkGetPhysicalDeviceFeatures": sig(
            "vkGetPhysicalDeviceFeatures", None, h,
            ctypes.POINTER(VkPhysicalDeviceFeatures)),
        "vkGetPhysicalDeviceQueueFamilyProperties": sig(
            "vkGetPhysicalDeviceQueueFamilyProperties", None, h, u32,
            ctypes.POINTER(VkQueueFamilyProperties)),
        "vkGetPhysicalDeviceMemoryProperties": sig(
            "vkGetPhysicalDeviceMemoryProperties", None, h,
            ctypes.POINTER(VkPhysicalDeviceMemoryProperties)),
        "vkCreateDevice": sig(
            "vkCreateDevice", I32, h, ctypes.POINTER(VkDeviceCreateInfo), p,
            ctypes.POINTER(h)),
        "vkDestroyDevice": sig("vkDestroyDevice", None, h, p),
        "vkGetDeviceQueue": sig("vkGetDeviceQueue", None, h, U32, U32, ctypes.POINTER(h)),
        "vkCreateShaderModule": sig(
            "vkCreateShaderModule", I32, h, ctypes.POINTER(VkShaderModuleCreateInfo),
            p, ctypes.POINTER(h)),
        "vkDestroyShaderModule": sig("vkDestroyShaderModule", None, h, h, p),
        "vkCreateDescriptorSetLayout": sig(
            "vkCreateDescriptorSetLayout", I32, h,
            ctypes.POINTER(VkDescriptorSetLayoutCreateInfo), p, ctypes.POINTER(h)),
        "vkDestroyDescriptorSetLayout": sig(
            "vkDestroyDescriptorSetLayout", None, h, h, p),
        "vkCreatePipelineLayout": sig(
            "vkCreatePipelineLayout", I32, h,
            ctypes.POINTER(VkPipelineLayoutCreateInfo), p, ctypes.POINTER(h)),
        "vkDestroyPipelineLayout": sig("vkDestroyPipelineLayout", None, h, h, p),
        "vkCreateComputePipelines": sig(
            "vkCreateComputePipelines", I32, h, h, U32,
            ctypes.POINTER(VkComputePipelineCreateInfo), p, ctypes.POINTER(h)),
        "vkDestroyPipeline": sig("vkDestroyPipeline", None, h, h, p),
        "vkCreateDescriptorPool": sig(
            "vkCreateDescriptorPool", I32, h,
            ctypes.POINTER(VkDescriptorPoolCreateInfo), p, ctypes.POINTER(h)),
        "vkDestroyDescriptorPool": sig("vkDestroyDescriptorPool", None, h, h, p),
        "vkAllocateDescriptorSets": sig(
            "vkAllocateDescriptorSets", I32, h,
            ctypes.POINTER(VkDescriptorSetAllocateInfo), ctypes.POINTER(h)),
        "vkUpdateDescriptorSets": sig(
            "vkUpdateDescriptorSets", None, h, U32,
            ctypes.POINTER(VkWriteDescriptorSet), U32, p),
        "vkCreateBuffer": sig(
            "vkCreateBuffer", I32, h, ctypes.POINTER(VkBufferCreateInfo), p,
            ctypes.POINTER(h)),
        "vkDestroyBuffer": sig("vkDestroyBuffer", None, h, h, p),
        "vkGetBufferMemoryRequirements": sig(
            "vkGetBufferMemoryRequirements", None, h, h,
            ctypes.POINTER(VkMemoryRequirements)),
        "vkAllocateMemory": sig(
            "vkAllocateMemory", I32, h, ctypes.POINTER(VkMemoryAllocateInfo), p,
            ctypes.POINTER(h)),
        "vkFreeMemory": sig("vkFreeMemory", None, h, h, p),
        "vkBindBufferMemory": sig("vkBindBufferMemory", I32, h, h, h, U64),
        "vkMapMemory": sig("vkMapMemory", I32, h, h, U64, U64, U32, ctypes.POINTER(p)),
        "vkUnmapMemory": sig("vkUnmapMemory", None, h, h),
        "vkFlushMappedMemoryRanges": sig(
            "vkFlushMappedMemoryRanges", I32, h, U32,
            ctypes.c_void_p),
        "vkInvalidateMappedMemoryRanges": sig(
            "vkInvalidateMappedMemoryRanges", I32, h, U32,
            ctypes.c_void_p),
        "vkCreateCommandPool": sig(
            "vkCreateCommandPool", I32, h, ctypes.POINTER(VkCommandPoolCreateInfo),
            p, ctypes.POINTER(h)),
        "vkDestroyCommandPool": sig("vkDestroyCommandPool", None, h, h, p),
        "vkAllocateCommandBuffers": sig(
            "vkAllocateCommandBuffers", I32, h,
            ctypes.POINTER(VkCommandBufferAllocateInfo), ctypes.POINTER(h)),
        "vkBeginCommandBuffer": sig(
            "vkBeginCommandBuffer", I32, h,
            ctypes.POINTER(VkCommandBufferBeginInfo)),
        "vkEndCommandBuffer": sig("vkEndCommandBuffer", I32, h),
        "vkCmdBindPipeline": sig("vkCmdBindPipeline", None, h, I32, h),
        "vkCmdBindDescriptorSets": sig(
            "vkCmdBindDescriptorSets", None, h, I32, h, U32, U32,
            ctypes.POINTER(h), U32, ctypes.c_void_p),
        "vkCmdPushConstants": sig(
            "vkCmdPushConstants", None, h, h, U32, U32, U32, p),
        "vkCmdDispatch": sig("vkCmdDispatch", None, h, U32, U32, U32),
        "vkCmdPipelineBarrier": sig(
            "vkCmdPipelineBarrier", None, h, U32, U32, U32, U32, p, U32,
            ctypes.POINTER(VkBufferMemoryBarrier), U32, p),
        "vkCreateQueryPool": sig(
            "vkCreateQueryPool", I32, h, ctypes.POINTER(VkQueryPoolCreateInfo),
            p, ctypes.POINTER(h)),
        "vkDestroyQueryPool": sig("vkDestroyQueryPool", None, h, h, p),
        "vkCmdResetQueryPool": sig("vkCmdResetQueryPool", None, h, h, U32, U32),
        "vkCmdWriteTimestamp": sig("vkCmdWriteTimestamp", None, h, U32, h, U32),
        "vkGetQueryPoolResults": sig(
            "vkGetQueryPoolResults", I32, h, h, U32, U32, ctypes.c_size_t, p,
            U64, U32),
        "vkQueueSubmit": sig(
            "vkQueueSubmit", I32, h, U32, ctypes.POINTER(VkSubmitInfo), h),
        "vkQueueWaitIdle": sig("vkQueueWaitIdle", I32, h),
        "vkDeviceWaitIdle": sig("vkDeviceWaitIdle", I32, h),
    }


def _check(result, what):
    if result != VK_SUCCESS:
        raise VulkanError(f"{what} failed with VkResult {result}")


def _device_record(props, features):
    name = props.deviceName.decode("utf-8", "replace").rstrip("\x00")
    return {
        "name": name,
        "vendor_id": int(props.vendorID),
        "device_id": int(props.deviceID),
        "device_type": int(props.deviceType),
        "api_version": int(props.apiVersion),
        "driver_version": int(props.driverVersion),
        "shader_float64": bool(features.shaderFloat64),
    }


def choose_device(devices):
    """Select exactly the required RX 6900 XT RADV; refuse llvmpipe/others."""
    for record in devices:
        name = record["name"].lower()
        if record["vendor_id"] != VENDOR_AMD or record["device_id"] != DEVICE_RX6900XT:
            continue
        if "llvmpipe" in name or "lavapipe" in name:
            continue
        if "radv" not in name:
            continue
        if not record.get("shader_float64"):
            raise VulkanError(
                "required AMD Radeon RX 6900 XT RADV exposes no shaderFloat64"
            )
        return record
    seen = ", ".join(
        f"{r['name']}({r['vendor_id']:#06x}:{r['device_id']:#06x})"
        for r in devices
    ) or "none"
    raise GPUUnavailable(
        "required Vulkan GPU AMD Radeon RX 6900 XT RADV "
        f"(0x{VENDOR_AMD:04x}:0x{DEVICE_RX6900XT:04x}, shaderFloat64) "
        f"was not found; refusing llvmpipe/other devices; seen: {seen}"
    )


def probe_device():
    lib = _load_libvulkan()
    fn = _bind(lib)
    app = VkApplicationInfo(
        sType=S_TYPE_APPLICATION_INFO, pNext=None,
        pApplicationName=b"catory-phase5-gpu", applicationVersion=1,
        pEngineName=b"none", engineVersion=1, apiVersion=(1 << 22),
    )
    ici = VkInstanceCreateInfo(
        sType=S_TYPE_INSTANCE_CREATE_INFO, pNext=None, flags=0,
        pApplicationInfo=ctypes.pointer(app), enabledLayerCount=0,
        ppEnabledLayerNames=None, enabledExtensionCount=0,
        ppEnabledExtensionNames=None,
    )
    instance = Handle()
    _check(fn["vkCreateInstance"](ctypes.byref(ici), None, ctypes.byref(instance)),
           "vkCreateInstance")
    try:
        count = U32(0)
        _check(fn["vkEnumeratePhysicalDevices"](instance, ctypes.byref(count), None),
               "vkEnumeratePhysicalDevices(count)")
        physical = (Handle * max(1, count.value))()
        actual = U32(count.value)
        result = fn["vkEnumeratePhysicalDevices"](
            instance, ctypes.byref(actual), physical)
        if result not in (VK_SUCCESS, VK_INCOMPLETE):
            _check(result, "vkEnumeratePhysicalDevices(list)")
        records = []
        chosen = None
        for index in range(actual.value):
            props = VkPhysicalDeviceProperties()
            features = VkPhysicalDeviceFeatures()
            fn["vkGetPhysicalDeviceProperties"](physical[index], ctypes.byref(props))
            fn["vkGetPhysicalDeviceFeatures"](physical[index], ctypes.byref(features))
            record = _device_record(props, features)
            record["physical_device"] = physical[index]
            records.append(record)
        chosen = choose_device(records)
        return chosen, records, lib, fn, instance
    except Exception:
        fn["vkDestroyInstance"](instance, None)
        raise


def device_info_public():
    chosen, records, lib, fn, instance = probe_device()
    fn["vkDestroyInstance"](instance, None)
    return {
        "required_device": {
            "vendor_id": VENDOR_AMD,
            "device_id": DEVICE_RX6900XT,
            "backend": "RADV",
            "shader_float64": True,
            "llvmpipe_excluded": True,
        },
        "selected": {k: v for k, v in chosen.items() if k != "physical_device"},
        "enumerated": [
            {k: v for k, v in r.items() if k != "physical_device"}
            for r in records
        ],
    }


class VulkanOperator:
    """One-process Vulkan compute operator and its measured execution."""

    def __init__(self, shader_path, ny, apps, vector):
        self.shader_path = Path(shader_path)
        self.ny = ny
        self.nx = 2 * ny
        self.stride = self.nx + 1
        self.nodes = (self.nx + 1) * (ny + 1)
        self.dofs = 2 * self.nodes
        self.apps = apps
        self.vector = vector
        self.lib = None
        self.fn = None
        self.instance = None
        self.device = None
        self.resources = []

    def _destroy(self):
        fn = self.fn
        if fn is None:
            return
        if self.device is not None:
            fn["vkDeviceWaitIdle"](self.device)
            for kind, handle in reversed(self.resources):
                if kind == "pipeline":
                    fn["vkDestroyPipeline"](self.device, handle, None)
                elif kind == "pipeline_layout":
                    fn["vkDestroyPipelineLayout"](self.device, handle, None)
                elif kind == "set_layout":
                    fn["vkDestroyDescriptorSetLayout"](self.device, handle, None)
                elif kind == "shader":
                    fn["vkDestroyShaderModule"](self.device, handle, None)
                elif kind == "pool":
                    fn["vkDestroyDescriptorPool"](self.device, handle, None)
                elif kind == "buffer":
                    fn["vkDestroyBuffer"](self.device, handle, None)
                elif kind == "memory":
                    fn["vkFreeMemory"](self.device, handle, None)
                elif kind == "command_pool":
                    fn["vkDestroyCommandPool"](self.device, handle, None)
                elif kind == "query_pool":
                    fn["vkDestroyQueryPool"](self.device, handle, None)
            fn["vkDestroyDevice"](self.device, None)
            self.device = None
        if self.instance is not None:
            fn["vkDestroyInstance"](self.instance, None)
            self.instance = None

    def close(self):
        self._destroy()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def initialize(self):
        if not self.shader_path.is_file():
            raise VulkanError(f"missing compiled shader: {self.shader_path}")
        chosen, records, lib, fn, instance = probe_device()
        self.lib = lib
        self.fn = fn
        self.instance = instance
        self.chosen = chosen
        physical = chosen["physical_device"]

        count = U32(0)
        fn["vkGetPhysicalDeviceQueueFamilyProperties"](
            physical, ctypes.byref(count), None)
        families = (VkQueueFamilyProperties * max(1, count.value))()
        fn["vkGetPhysicalDeviceQueueFamilyProperties"](
            physical, ctypes.byref(count), families)
        queue_family = None
        for index in range(count.value):
            if families[index].queueFlags & VK_QUEUE_COMPUTE_BIT:
                queue_family = index
                break
        if queue_family is None:
            raise VulkanError("physical device has no compute queue family")
        self.queue_family = queue_family
        timestamp_bits = int(families[queue_family].timestampValidBits)

        props = VkPhysicalDeviceProperties()
        features = VkPhysicalDeviceFeatures()
        fn["vkGetPhysicalDeviceProperties"](physical, ctypes.byref(props))
        fn["vkGetPhysicalDeviceFeatures"](physical, ctypes.byref(features))
        if not features.shaderFloat64:
            raise VulkanError("shaderFloat64 feature is not exposed")
        limits = props.limits
        workgroups = (self.nodes + WORKGROUP_SIZE - 1) // WORKGROUP_SIZE
        checks = [
            ("maxStorageBufferRange", limits.maxStorageBufferRange >= self.dofs * 8),
            ("maxComputeSharedMemorySize", limits.maxComputeSharedMemorySize >= 576),
            ("maxComputeWorkGroupInvocations",
             limits.maxComputeWorkGroupInvocations >= WORKGROUP_SIZE),
            ("maxComputeWorkGroupSize[0]",
             limits.maxComputeWorkGroupSize[0] >= WORKGROUP_SIZE),
            ("maxComputeWorkGroupCount[0]",
             limits.maxComputeWorkGroupCount[0] >= workgroups),
            ("maxPushConstantsSize", limits.maxPushConstantsSize >= 16),
            ("maxPerStageDescriptorStorageBuffers",
             limits.maxPerStageDescriptorStorageBuffers >= 2),
            ("maxDescriptorSetStorageBuffers",
             limits.maxDescriptorSetStorageBuffers >= 2),
            ("maxMemoryAllocationCount",
             limits.maxMemoryAllocationCount >= 2),
        ]
        for name, ok in checks:
            if not ok:
                raise VulkanError(f"device limit too small: {name}")
        self.limits = {
            "maxStorageBufferRange": int(limits.maxStorageBufferRange),
            "maxComputeSharedMemorySize": int(limits.maxComputeSharedMemorySize),
            "maxComputeWorkGroupInvocations": int(limits.maxComputeWorkGroupInvocations),
            "maxComputeWorkGroupSize": [int(v) for v in limits.maxComputeWorkGroupSize],
            "maxComputeWorkGroupCount": [int(v) for v in limits.maxComputeWorkGroupCount],
            "maxPushConstantsSize": int(limits.maxPushConstantsSize),
            "maxPerStageDescriptorStorageBuffers":
                int(limits.maxPerStageDescriptorStorageBuffers),
            "maxDescriptorSetStorageBuffers":
                int(limits.maxDescriptorSetStorageBuffers),
            "minStorageBufferOffsetAlignment":
                int(limits.minStorageBufferOffsetAlignment),
            "minMemoryMapAlignment": int(limits.minMemoryMapAlignment),
            "timestampComputeAndGraphics": bool(limits.timestampComputeAndGraphics),
            "timestampPeriod": float(limits.timestampPeriod),
            "queue_timestamp_valid_bits": timestamp_bits,
            "required_checks": {name: ok for name, ok in checks},
        }
        self.timestamp_bits = timestamp_bits

        priority = F32(1.0)
        queue_info = VkDeviceQueueCreateInfo(
            sType=S_TYPE_DEVICE_QUEUE_CREATE_INFO, pNext=None, flags=0,
            queueFamilyIndex=queue_family, queueCount=1,
            pQueuePriorities=ctypes.pointer(priority),
        )
        enabled = VkPhysicalDeviceFeatures()
        enabled.shaderFloat64 = 1
        device_info = VkDeviceCreateInfo(
            sType=S_TYPE_DEVICE_CREATE_INFO, pNext=None, flags=0,
            queueCreateInfoCount=1, pQueueCreateInfos=ctypes.pointer(queue_info),
            enabledLayerCount=0, ppEnabledLayerNames=None,
            enabledExtensionCount=0, ppEnabledExtensionNames=None,
            pEnabledFeatures=ctypes.pointer(enabled),
        )
        device = Handle()
        _check(fn["vkCreateDevice"](
            physical, ctypes.byref(device_info), None, ctypes.byref(device)),
            "vkCreateDevice")
        self.device = device
        queue = Handle()
        fn["vkGetDeviceQueue"](device, queue_family, 0, ctypes.byref(queue))
        self.queue = queue

        code = self.shader_path.read_bytes()
        if len(code) == 0 or len(code) % 4:
            raise VulkanError("compiled shader has an invalid SPIR-V size")
        code_array = (U32 * (len(code) // 4)).from_buffer_copy(code)
        shader_info = VkShaderModuleCreateInfo(
            sType=S_TYPE_SHADER_MODULE_CREATE_INFO, pNext=None, flags=0,
            codeSize=len(code), pCode=code_array,
        )
        shader = Handle()
        _check(fn["vkCreateShaderModule"](
            device, ctypes.byref(shader_info), None, ctypes.byref(shader)),
            "vkCreateShaderModule")
        self.resources.append(("shader", shader))

        bindings = (VkDescriptorSetLayoutBinding * 2)(
            VkDescriptorSetLayoutBinding(
                binding=0, descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount=1, stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers=None),
            VkDescriptorSetLayoutBinding(
                binding=1, descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount=1, stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers=None),
        )
        set_layout_info = VkDescriptorSetLayoutCreateInfo(
            sType=S_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, pNext=None,
            flags=0, bindingCount=2, pBindings=bindings,
        )
        set_layout = Handle()
        _check(fn["vkCreateDescriptorSetLayout"](
            device, ctypes.byref(set_layout_info), None,
            ctypes.byref(set_layout)), "vkCreateDescriptorSetLayout")
        self.resources.append(("set_layout", set_layout))

        push_range = VkPushConstantRange(
            stageFlags=VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)
        layout_info = VkPipelineLayoutCreateInfo(
            sType=S_TYPE_PIPELINE_LAYOUT_CREATE_INFO, pNext=None, flags=0,
            setLayoutCount=1, pSetLayouts=ctypes.pointer(set_layout),
            pushConstantRangeCount=1, pPushConstantRanges=ctypes.pointer(push_range),
        )
        pipeline_layout = Handle()
        _check(fn["vkCreatePipelineLayout"](
            device, ctypes.byref(layout_info), None,
            ctypes.byref(pipeline_layout)), "vkCreatePipelineLayout")
        self.resources.append(("pipeline_layout", pipeline_layout))
        self.set_layout = set_layout
        self.pipeline_layout = pipeline_layout

        stage = VkPipelineShaderStageCreateInfo(
            sType=S_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, pNext=None, flags=0,
            stage=VK_SHADER_STAGE_COMPUTE_BIT, module=shader,
            pName=b"main", pSpecializationInfo=None,
        )
        pipeline_info = VkComputePipelineCreateInfo(
            sType=S_TYPE_COMPUTE_PIPELINE_CREATE_INFO, pNext=None, flags=0,
            stage=stage, layout=pipeline_layout, basePipelineHandle=None,
            basePipelineIndex=-1,
        )
        pipeline = Handle()
        _check(fn["vkCreateComputePipelines"](
            device, None, 1, ctypes.byref(pipeline_info), None,
            ctypes.byref(pipeline)), "vkCreateComputePipelines")
        self.resources.append(("pipeline", pipeline))
        self.pipeline = pipeline

        mem_props = VkPhysicalDeviceMemoryProperties()
        fn["vkGetPhysicalDeviceMemoryProperties"](physical, ctypes.byref(mem_props))
        memory_type = None
        for index in range(mem_props.memoryTypeCount):
            flags = mem_props.memoryTypes[index].propertyFlags
            if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT and
                    flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT):
                memory_type = index
                break
        if memory_type is None:
            raise VulkanError("no host-visible coherent memory type available")
        self.memory_type = memory_type
        self.memory_type_flags = int(mem_props.memoryTypes[memory_type].propertyFlags)
        self.memory_type_device_local = bool(
            self.memory_type_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
        self.heap_size = int(mem_props.memoryHeaps[
            mem_props.memoryTypes[memory_type].heapIndex].size)

        bytes_total = self.dofs * 8
        self.bytes_total = bytes_total
        self.buffers = {}
        self.memories = {}
        self.mapped = {}
        for label in ("x", "y"):
            buffer_info = VkBufferCreateInfo(
                sType=S_TYPE_BUFFER_CREATE_INFO, pNext=None, flags=0,
                size=bytes_total, usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                sharingMode=VK_SHARING_MODE_EXCLUSIVE,
                queueFamilyIndexCount=0, pQueueFamilyIndices=None,
            )
            buffer = Handle()
            _check(fn["vkCreateBuffer"](
                device, ctypes.byref(buffer_info), None,
                ctypes.byref(buffer)), f"vkCreateBuffer({label})")
            self.resources.append(("buffer", buffer))
            reqs = VkMemoryRequirements()
            fn["vkGetBufferMemoryRequirements"](
                device, buffer, ctypes.byref(reqs))
            alloc_info = VkMemoryAllocateInfo(
                sType=S_TYPE_MEMORY_ALLOCATE_INFO, pNext=None,
                allocationSize=reqs.size, memoryTypeIndex=memory_type,
            )
            memory = Handle()
            _check(fn["vkAllocateMemory"](
                device, ctypes.byref(alloc_info), None,
                ctypes.byref(memory)), f"vkAllocateMemory({label})")
            self.resources.append(("memory", memory))
            _check(fn["vkBindBufferMemory"](
                device, buffer, memory, 0), f"vkBindBufferMemory({label})")
            ptr = ctypes.c_void_p()
            _check(fn["vkMapMemory"](
                device, memory, 0, bytes_total, 0, ctypes.byref(ptr)),
                f"vkMapMemory({label})")
            self.buffers[label] = buffer
            self.memories[label] = memory
            self.mapped[label] = ptr

        pool_size = VkDescriptorPoolSize(
            type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=2)
        pool_info = VkDescriptorPoolCreateInfo(
            sType=S_TYPE_DESCRIPTOR_POOL_CREATE_INFO, pNext=None, flags=0,
            maxSets=1, poolSizeCount=1, pPoolSizes=ctypes.pointer(pool_size),
        )
        pool = Handle()
        _check(fn["vkCreateDescriptorPool"](
            device, ctypes.byref(pool_info), None, ctypes.byref(pool)),
            "vkCreateDescriptorPool")
        self.resources.append(("pool", pool))
        alloc = VkDescriptorSetAllocateInfo(
            sType=S_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, pNext=None,
            descriptorPool=pool, descriptorSetCount=1,
            pSetLayouts=ctypes.pointer(set_layout),
        )
        descriptor_set = Handle()
        _check(fn["vkAllocateDescriptorSets"](
            device, ctypes.byref(alloc), ctypes.byref(descriptor_set)),
            "vkAllocateDescriptorSets")
        buffer_infos = (VkDescriptorBufferInfo * 2)(
            VkDescriptorBufferInfo(buffer=self.buffers["x"], offset=0,
                                   range=bytes_total),
            VkDescriptorBufferInfo(buffer=self.buffers["y"], offset=0,
                                   range=bytes_total),
        )
        writes = (VkWriteDescriptorSet * 2)(
            VkWriteDescriptorSet(
                sType=S_TYPE_WRITE_DESCRIPTOR_SET, pNext=None,
                dstSet=descriptor_set, dstBinding=0, dstArrayElement=0,
                descriptorCount=1,
                descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo=None,
                pBufferInfo=ctypes.pointer(buffer_infos[0]),
                pTexelBufferView=None),
            VkWriteDescriptorSet(
                sType=S_TYPE_WRITE_DESCRIPTOR_SET, pNext=None,
                dstSet=descriptor_set, dstBinding=1, dstArrayElement=0,
                descriptorCount=1,
                descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo=None,
                pBufferInfo=ctypes.pointer(buffer_infos[1]),
                pTexelBufferView=None),
        )
        fn["vkUpdateDescriptorSets"](device, 2, writes, 0, None)
        self.descriptor_set = descriptor_set

        pool_info = VkCommandPoolCreateInfo(
            sType=S_TYPE_COMMAND_POOL_CREATE_INFO, pNext=None, flags=0,
            queueFamilyIndex=queue_family,
        )
        command_pool = Handle()
        _check(fn["vkCreateCommandPool"](
            device, ctypes.byref(pool_info), None, ctypes.byref(command_pool)),
            "vkCreateCommandPool")
        self.resources.append(("command_pool", command_pool))
        cb_info = VkCommandBufferAllocateInfo(
            sType=S_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, pNext=None,
            commandPool=command_pool, level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount=1,
        )
        command_buffer = Handle()
        _check(fn["vkAllocateCommandBuffers"](
            device, ctypes.byref(cb_info), ctypes.byref(command_buffer)),
            "vkAllocateCommandBuffers")
        self.command_buffer = command_buffer

        self.use_timestamp = timestamp_bits > 0
        self.query_pool = None
        if self.use_timestamp:
            qp_info = VkQueryPoolCreateInfo(
                sType=S_TYPE_QUERY_POOL_CREATE_INFO, pNext=None, flags=0,
                queryType=VK_QUERY_TYPE_TIMESTAMP, queryCount=2,
                pipelineStatistics=0,
            )
            query_pool = Handle()
            _check(fn["vkCreateQueryPool"](
                device, ctypes.byref(qp_info), None, ctypes.byref(query_pool)),
                "vkCreateQueryPool")
            self.resources.append(("query_pool", query_pool))
            self.query_pool = query_pool

        self.memory_info = {
            "buffer_bytes_each": bytes_total,
            "buffer_bytes_total": 2 * bytes_total,
            "allocation_bytes_each": int(reqs.size),
            "memory_type_index": memory_type,
            "memory_type_flags": self.memory_type_flags,
            "memory_type_host_visible": True,
            "memory_type_host_coherent": True,
            "memory_type_device_local": self.memory_type_device_local,
            "heap_size_bytes": self.heap_size,
        }
        self.workgroups = workgroups

    def execute(self):
        fn = self.fn
        t = {}
        # Upload input x by copying into host-visible mapped storage buffer.
        start = time.perf_counter_ns()
        source = (ctypes.c_double * self.dofs)(*self.vector)
        ctypes.memmove(self.mapped["x"], source, self.bytes_total)
        xrange = VkMappedMemoryRange(
            sType=S_TYPE_MAPPED_MEMORY_RANGE, pNext=None,
            memory=self.memories["x"], offset=0, size=VK_WHOLE_SIZE)
        _check(fn["vkFlushMappedMemoryRanges"](
            self.device, 1, ctypes.byref(xrange)), "vkFlushMappedMemoryRanges")
        upload_done = time.perf_counter_ns()
        t["upload_ns"] = upload_done - start

        # Record one command buffer: host->compute barrier, optional timestamps,
        # app dispatches with write-after-write barriers, final host read barrier.
        begin = time.perf_counter_ns()
        begin_info = VkCommandBufferBeginInfo(
            sType=S_TYPE_COMMAND_BUFFER_BEGIN_INFO, pNext=None,
            flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo=None,
        )
        _check(fn["vkBeginCommandBuffer"](self.command_buffer, ctypes.byref(begin_info)),
               "vkBeginCommandBuffer")
        if self.use_timestamp:
            fn["vkCmdResetQueryPool"](self.command_buffer, self.query_pool, 0, 2)
        host_to_compute = VkMemoryBarrier(
            sType=S_TYPE_MEMORY_BARRIER, pNext=None,
            srcAccessMask=VK_ACCESS_HOST_WRITE_BIT,
            dstAccessMask=VK_ACCESS_SHADER_READ_BIT,
        )
        fn["vkCmdPipelineBarrier"](
            self.command_buffer, VK_PIPELINE_STAGE_HOST_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
            ctypes.byref(host_to_compute), 0, None, 0, None)
        if self.use_timestamp:
            fn["vkCmdWriteTimestamp"](
                self.command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                self.query_pool, 0)
        fn["vkCmdBindPipeline"](
            self.command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline)
        sets = (Handle * 1)(self.descriptor_set)
        fn["vkCmdBindDescriptorSets"](
            self.command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
            self.pipeline_layout, 0, 1, sets, 0, None)
        push_values = (U32 * 4)(self.ny, self.nx, self.stride, self.nodes)
        fn["vkCmdPushConstants"](
            self.command_buffer, self.pipeline_layout,
            VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, push_values)
        for app in range(self.apps):
            fn["vkCmdDispatch"](
                self.command_buffer, self.workgroups, 1, 1)
            if app + 1 < self.apps:
                barrier = VkMemoryBarrier(
                    sType=S_TYPE_MEMORY_BARRIER, pNext=None,
                    srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,
                    dstAccessMask=VK_ACCESS_SHADER_WRITE_BIT,
                )
                fn["vkCmdPipelineBarrier"](
                    self.command_buffer,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                    ctypes.byref(barrier), 0, None, 0, None)
        compute_to_host = VkMemoryBarrier(
            sType=S_TYPE_MEMORY_BARRIER, pNext=None,
            srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask=VK_ACCESS_HOST_READ_BIT,
        )
        fn["vkCmdPipelineBarrier"](
            self.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
            ctypes.byref(compute_to_host), 0, None, 0, None)
        if self.use_timestamp:
            fn["vkCmdWriteTimestamp"](
                self.command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                self.query_pool, 1)
        _check(fn["vkEndCommandBuffer"](self.command_buffer),
               "vkEndCommandBuffer")
        record_done = time.perf_counter_ns()
        t["record_ns"] = record_done - begin

        submit_start = time.perf_counter_ns()
        submit = VkSubmitInfo(
            sType=S_TYPE_SUBMIT_INFO, pNext=None, waitSemaphoreCount=0,
            pWaitSemaphores=None, pWaitDstStageMask=None,
            commandBufferCount=1,
            pCommandBuffers=ctypes.pointer(self.command_buffer),
            signalSemaphoreCount=0, pSignalSemaphores=None,
        )
        _check(fn["vkQueueSubmit"](self.queue, 1, ctypes.byref(submit), None),
               "vkQueueSubmit")
        _check(fn["vkQueueWaitIdle"](self.queue), "vkQueueWaitIdle")
        submit_done = time.perf_counter_ns()
        t["submit_wall_ns"] = submit_done - submit_start

        gpu_timestamp_ns = None
        if self.use_timestamp:
            results = (U64 * 2)()
            _check(fn["vkGetQueryPoolResults"](
                self.device, self.query_pool, 0, 2, 16, results, 8,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                "vkGetQueryPoolResults")
            delta = int(results[1]) - int(results[0])
            bits = self.timestamp_bits
            if bits < 64:
                delta &= (1 << bits) - 1
            if delta < 0:
                raise VulkanError("negative GPU timestamp delta")
            gpu_timestamp_ns = delta * float(self.limits["timestampPeriod"])
        t["gpu_timestamp_ns"] = gpu_timestamp_ns

        # Read back y: invalidate, verify full bytes from mapped GPU buffer.
        readback_start = time.perf_counter_ns()
        yrange = VkMappedMemoryRange(
            sType=S_TYPE_MAPPED_MEMORY_RANGE, pNext=None,
            memory=self.memories["y"], offset=0, size=VK_WHOLE_SIZE)
        _check(fn["vkInvalidateMappedMemoryRanges"](
            self.device, 1, ctypes.byref(yrange)),
            "vkInvalidateMappedMemoryRanges")
        raw = ctypes.string_at(self.mapped["y"], self.bytes_total)
        if len(raw) != self.bytes_total:
            raise VulkanError("short readback from GPU output buffer")
        values = list((ctypes.c_double * self.dofs).from_buffer_copy(raw))
        readback_done = time.perf_counter_ns()
        t["readback_ns"] = readback_done - readback_start
        t["output_raw_sha256"] = hashlib.sha256(raw).hexdigest()
        return values, t

    def validate_output(self, values):
        if len(values) != self.dofs:
            raise VulkanError("GPU output length mismatch")
        for index, value in enumerate(values):
            if not math.isfinite(value):
                raise VulkanError(f"non-finite GPU output at dof {index}")
        stride = self.stride
        middle = (self.ny // 2) * stride
        top = self.ny * stride
        fixed = (2 * middle, 2 * middle + 1, 2 * top)
        for dof in fixed:
            if values[dof] != 0.0:
                raise VulkanError(f"GPU fixed dof {dof} is not exactly zero")
        checksum = self.apps * (values[0] + values[-1])
        if not math.isfinite(checksum):
            raise VulkanError("non-finite GPU checksum")
        return checksum, list(fixed)


def _parse_vector_file(path, expected, limit):
    try:
        path = Path(path)
        stat = path.stat()
    except OSError as error:
        raise VulkanError(f"cannot stat input vector: {error}") from error
    if not path.is_file() or stat.st_size > limit:
        raise VulkanError(
            f"input vector must be a regular file of at most {limit} bytes")
    raw = path.read_bytes()[: limit + 1]
    if len(raw) > limit:
        raise VulkanError("input vector exceeds bounded read limit")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise VulkanError("input vector is not UTF-8 text") from error
    values = []
    for token in text.replace("\n", " ").replace("\r", " ").replace("\t", " ").split(" "):
        if not token:
            continue
        if len(values) >= expected:
            raise VulkanError("input vector has too many values")
        try:
            value = float(token)
        except ValueError as error:
            raise VulkanError(f"malformed vector value '{token[:40]}'") from error
        if not math.isfinite(value):
            raise VulkanError("non-finite value in input vector")
        values.append(value)
    if len(values) != expected:
        raise VulkanError(
            f"input vector has {len(values)} values, expected {expected}")
    return values


def _validate_case(ny, apps):
    if isinstance(ny, bool) or not isinstance(ny, int):
        raise VulkanError("ny must be an integer")
    if ny < 2 or ny % 2 or ny > MAX_NY:
        raise VulkanError(f"ny must be an even integer in [2, {MAX_NY}]")
    nx = 2 * ny
    nodes = (nx + 1) * (ny + 1)
    dofs = 2 * nodes
    if dofs > MAX_DOFS:
        raise VulkanError(f"dofs {dofs} exceed cap {MAX_DOFS}")
    if isinstance(apps, bool) or not isinstance(apps, int):
        raise VulkanError("apps must be an integer")
    if apps < 1 or apps > MAX_APPS:
        raise VulkanError(f"apps must be in [1, {MAX_APPS}]")
    return nx, nodes, dofs


def main(argv=None):
    started = time.perf_counter_ns()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--shader", type=Path, default=Path(__file__).parent / "build" / "operator.spv")
    parser.add_argument("--ny", type=int)
    parser.add_argument("--apps", type=int, default=1)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.probe:
            print(json.dumps(device_info_public(), sort_keys=True))
            return 0
        if args.ny is None or args.input is None or args.output is None:
            parser.error("--ny, --input and --output are required unless --probe")
        nx, nodes, dofs = _validate_case(args.ny, args.apps)
        read_start = time.perf_counter_ns()
        limit = VECTOR_BYTES_PER_DOF * dofs + VECTOR_BYTES_SLACK
        vector = _parse_vector_file(args.input, dofs, limit)
        read_done = time.perf_counter_ns()
        with VulkanOperator(args.shader, args.ny, args.apps, vector) as op:
            init_start = time.perf_counter_ns()
            op.initialize()
            init_done = time.perf_counter_ns()
            values, timings = op.execute()
            checksum, fixed = op.validate_output(values)
            write_start = time.perf_counter_ns()
            with open(args.output, "w") as stream:
                for value in values:
                    stream.write(f"{value!r}\n")
            write_done = time.perf_counter_ns()
            report = {
                "backend": "vulkan_compute_fp64",
                "ny": args.ny,
                "nx": nx,
                "nodes": nodes,
                "elements": 2 * nx * args.ny,
                "dofs": dofs,
                "apps": args.apps,
                "workgroup_size": WORKGROUP_SIZE,
                "workgroups": op.workgroups,
                "device": {
                    "name": op.chosen["name"],
                    "vendor_id": op.chosen["vendor_id"],
                    "device_id": op.chosen["device_id"],
                    "driver_version": op.chosen["driver_version"],
                    "api_version": op.chosen["api_version"],
                    "shader_float64": op.chosen["shader_float64"],
                },
                "limits": op.limits,
                "memory": op.memory_info,
                "fixed_dofs": fixed,
                "checksum": checksum,
                "output_raw_sha256": timings["output_raw_sha256"],
                "output_file_sha256": hashlib.sha256(
                    Path(args.output).read_bytes()).hexdigest(),
                "read_ns": read_done - read_start,
                "init_ns": init_done - init_start,
                "upload_ns": timings["upload_ns"],
                "record_ns": timings["record_ns"],
                "submit_wall_ns": timings["submit_wall_ns"],
                "gpu_timestamp_ns": timings["gpu_timestamp_ns"],
                "readback_ns": timings["readback_ns"],
                "write_ns": write_done - write_start,
                "end_to_end_with_transfers_ns": (
                    timings["upload_ns"] + timings["record_ns"] +
                    timings["submit_wall_ns"] + timings["readback_ns"]
                ),
                "total_ns": write_done - started,
                "result_values_read": len(values),
            }
            print("timing " + json.dumps(report, sort_keys=True, allow_nan=False),
                  file=sys.stderr)
        return 0
    except (VulkanError, OSError) as error:
        print(f"p5gpu-vulkan: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
