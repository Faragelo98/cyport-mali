#!/usr/bin/env python3
"""Apply hotfix 4 mem_resources.inl hunks to the Mac build copy (adapted: Mac file
differs from the local baseline in line numbers and the ASTC block placement).
All replacements are asserted single-occurrence; nothing is written unless all pass."""
import sys

p = 'runtime/graphics/metal/metal_runtime_mem_resources.inl'
s = open(p, encoding='utf-8').read()

def rep(old, new, name):
    global s
    n = s.count(old)
    assert n == 1, f'{name}: found {n} occurrences, expected 1'
    s = s.replace(old, new)
    print(f'{name}: replaced', flush=True)

rep('        VkFormat vk_fmt = mtl_pixel_format_to_vk(desc->pixel_format);',
    '        // 0.1.312 hotfix 4: the 16-bit UNORM/SNORM -> SFLOAT remap applies only when the guest marks the texture\n'
    '        // RenderTarget (MTLTextureUsage 0x4). A non-RT texture keeps its native VkFormat (77/78/91/92) so a\n'
    '        // copyFromBuffer upload of raw uint16/int16 texels is not reinterpreted as half-floats.\n'
    '        VkFormat vk_fmt = mtl_pixel_format_to_vk(desc->pixel_format, (desc->usage & 0x4) != 0);',
    'dev_new_texture')

rep('    if (fmt) audit_format_use(fmt, 8u | 1u, "newTextureView");',
    '    // 0.1.312 hotfix 4: a view of a render-target parent is remapped like the parent (bit2); a view of a non-RT\n'
    '    // parent keeps the native format, matching the image the parent was created with.\n'
    '    if (fmt) audit_format_use(fmt, 8u | 1u | (t && (t->usage & 0x4) ? 4u : 0u), "newTextureView");',
    'tex_new_view audit')

rep('        VkFormat vk_fmt = mtl_pixel_format_to_vk(v->mtl_pixel_format);',
    '        VkFormat vk_fmt = mtl_pixel_format_to_vk(v->mtl_pixel_format, (t->usage & 0x4) != 0);',
    'tex_new_view vk_fmt')

open(p, 'w', encoding='utf-8').write(s)
print('WROTE', p, flush=True)
