"""Cho tab bị bỏ quên tạm nghỉ.

Tab nào còn mở cũng giữ kết nối WebSocket, và Azure không tắt app khi còn kết nối. Hết thời gian chờ, tab chuyển
sang một trang tĩnh không có WebSocket để app được tắt.
"""

import streamlit as st
from starlette.requests import Request
from starlette.responses import HTMLResponse
from starlette.routing import Route

PATH = "/paused"
# Phải dài hơn thời gian chờ một câu trả lời (CHAT_TIMEOUT_SECONDS = 240).
IDLE_SECONDS = 600

# shortcut: câu hỏi đang gõ dở sẽ mất, lưu vào sessionStorage nếu người dùng phàn nàn.
_WATCH = f"""<script>
if (!window.idleWatch) {{
  window.idleWatch = true;
  let timer;
  const restart = () => {{
    clearTimeout(timer);
    timer = setTimeout(() => location.replace('{PATH}' + location.search), {IDLE_SECONDS * 1000});
  }};
  for (const event of ['pointerdown', 'pointermove', 'keydown', 'wheel', 'touchmove', 'focus'])
    addEventListener(event, restart, {{capture: true, passive: true}});
  restart();
}}
</script>"""

_PAGE = """<!doctype html>
<html lang="vi">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tạm nghỉ - Sổ tay Sinh viên HCMUS</title>
<style>
  body { font: 1.1rem/1.6 system-ui, sans-serif; max-width: 32rem; margin: 20vh auto; padding: 0 1rem; text-align: center }
  a { display: inline-block; padding: .6rem 1.5rem; border-radius: .5rem; background: #1f5fa8; color: #fff; text-decoration: none }
</style>
<h1>Trang đang tạm nghỉ</h1>
<p>Bạn đã không dùng trang một lúc. Cuộc trò chuyện vẫn còn nguyên.</p>
<p><a id="resume" href="/">Tiếp tục</a></p>
<p><small>Có thể mất khoảng nửa phút để mở lại.</small></p>
<script>document.getElementById('resume').search = location.search</script>
</html>"""


def watch() -> None:
    st.html(_WATCH, unsafe_allow_javascript=True)


async def _paused(_: Request) -> HTMLResponse:
    return HTMLResponse(_PAGE)


route = Route(PATH, _paused)
