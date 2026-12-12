#!/usr/bin/env python3
"""0.1.312 hotfix 3b (Mac-side only): the 0.1.310 async-PSO flip (default ON) exists in
the Mac tree but NOT in the local 0.1.312 baseline, so hotfix 3's patch did not revert
it. Flip the default back to OFF until boot is verified; the marker now OPTS IN.
All replacements are asserted single-occurrence; nothing is written unless all pass."""

def edit(path, pairs):
    s = open(path, encoding='utf-8').read()
    for old, new, name in pairs:
        n = s.count(old)
        assert n == 1, f'{path} {name}: found {n}, expected 1'
        s = s.replace(old, new)
        print(f'{path} {name}: replaced', flush=True)
    open(path, 'w', encoding='utf-8').write(s)
    print(f'WROTE {path}', flush=True)

edit('runtime/game/cp2077_markers.hpp', [
    ('    bool async_render_pso = true;   // cyport_sync_pso_compile = false: render PSOs compiled by the pool (on by default since 0.1.310; the Arm driver offers no pipeline libraries, so this is the only background path)',
     '    bool async_render_pso = false;  // 0.1.312 hotfix 3b: off by default again until boot is verified (was on by default since 0.1.310); marker cyport_async_pso_compile turns it on',
     'default'),
])

edit('runtime/graphics/metal/metal_api.hpp', [
    ('    // for PSOs one at a time from one loader thread, so new areas compiled on one core (log 102856: 27 windows of 10 s\n'
     '    // with ~10 s of compiling). On by default since 0.1.310 (the marker file cyport_sync_pso_compile turns it off):',
     '    // for PSOs one at a time from one loader thread, so new areas compiled on one core (log 102856: 27 windows of 10 s\n'
     '    // with ~10 s of compiling). Off by default again since 0.1.312 hotfix 3b until boot is verified (was on by\n'
     '    // default since 0.1.310; the marker file cyport_async_pso_compile turns it on):',
     'comment'),
    ('    bool async_render_pso = true;',
     '    bool async_render_pso = false;',
     'default'),
])

edit('runtime/game/cp2077_markers.cpp', [
    ('    // Render PSOs compiled by the compile pool (0.1.267 experiment, off by default 0.1.269-0.1.309, on by default\n'
     '    // since 0.1.310): the Arm driver offers no VK_EXT_graphics_pipeline_library, so the pool is the only way a',
     '    // Render PSOs compiled by the compile pool (0.1.267 experiment, off by default 0.1.269-0.1.309, on by default\n'
     '    // since 0.1.310, off again by default since 0.1.312 hotfix 3b until boot is verified): the Arm driver offers no\n'
     '    // VK_EXT_graphics_pipeline_library, so the pool is the only way a',
     'comment'),
    ('    // whether it stays on. The marker below reverts to synchronous compiles.\n'
     '    if (const std::string p = marker("cyport_sync_pso_compile"); file_exists(p)) {\n'
     '        m.async_render_pso = false;\n'
     '        CYP_LOGW(kTag, "%s exists: render PSOs compiled synchronously in the game\'s call (no background pool)", p.c_str());\n'
     '    }',
     '    // whether it stays on. The marker below opts back into the pool (hotfix 3b default is synchronous).\n'
     '    if (const std::string p = marker("cyport_async_pso_compile"); file_exists(p)) {\n'
     '        m.async_render_pso = true;\n'
     '        CYP_LOGW(kTag, "%s exists: render PSOs compiled by the background pool", p.c_str());\n'
     '    }',
     'marker'),
])
print('ALL DONE', flush=True)
