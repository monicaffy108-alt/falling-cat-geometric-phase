"""
debug_viewer.py — 逐步排查 viewer 问题
每一步都打印，看看卡在哪
"""

import sys
print("Step 0: 开始执行")
sys.stdout.flush()

try:
    print("Step 1: 导入 mujoco...")
    sys.stdout.flush()
    import mujoco
    print(f"  ✓ mujoco {mujoco.__version__}")
    sys.stdout.flush()
except Exception as e:
    print(f"  ✗ 失败: {e}")
    sys.exit(1)

try:
    print("Step 2: 导入 glfw...")
    sys.stdout.flush()
    import glfw
    print(f"  ✓ glfw {glfw.__version__ if hasattr(glfw, '__version__') else 'ok'}")
    sys.stdout.flush()
except Exception as e:
    print(f"  ✗ 失败: {e}")
    sys.exit(1)

try:
    print("Step 3: glfw 初始化...")
    sys.stdout.flush()
    if not glfw.init():
        print("  ✗ glfw.init() 返回 False")
        sys.exit(1)
    print("  ✓ glfw.init() 成功")
    sys.stdout.flush()
except Exception as e:
    print(f"  ✗ 失败: {e}")
    sys.exit(1)

try:
    print("Step 4: 创建一个简单的 GLFW 窗口...")
    sys.stdout.flush()
    window = glfw.create_window(800, 600, "Test Window", None, None)
    if not window:
        print("  ✗ create_window 返回 None（窗口创建失败）")
        glfw.terminate()
        sys.exit(1)
    print("  ✓ 窗口创建成功！")
    sys.stdout.flush()
except Exception as e:
    print(f"  ✗ 失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    print("Step 5: 显示窗口...")
    sys.stdout.flush()
    glfw.show_window(window)
    print("  ✓ 窗口已显示")
    sys.stdout.flush()
except Exception as e:
    print(f"  ✗ 失败: {e}")
    sys.exit(1)

try:
    print("Step 6: 渲染 2 秒，你应该能看到一个黑色窗口...")
    sys.stdout.flush()
    import time
    start = time.time()
    count = 0
    while time.time() - start < 2.0:
        glfw.poll_events()
        # 不 swap buffer，就是黑窗口
        count += 1
        if count % 1000 == 0:
            print(f"  运行中... ({time.time()-start:.1f}s)")
            sys.stdout.flush()
    
    print(f"  ✓ 2 秒渲染完成，共 {count} 帧")
    sys.stdout.flush()
except Exception as e:
    print(f"  ✗ 失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n✅ GLFW 窗口测试通过！窗口应该弹出来过。")
print("   如果没看到窗口，可能是被其他窗口挡住了，或者 macOS 权限问题。")

glfw.destroy_window(window)
glfw.terminate()
