"""On-screen rendering must not re-enter itself from window events.

On Windows, moving, resizing or clicking the window delivers paint and resize events
while ``render_to_window`` is dispatching events. The handlers used to render (and
dispatch events) themselves, so each event nested another render until the window
froze and memory kept growing.
"""
import pytest

from airlift.tests.util import generate_environment


class _StubWindow:
    def switch_to(self):
        pass

    def clear(self):
        pass

    def flip(self):
        pass

    def close(self):
        pass


def _env():
    env = generate_environment(num_of_airports=4, num_of_agents=2)
    env.reset(seed=1)
    return env


def test_events_dispatched_during_a_frame_do_not_render_again(monkeypatch):
    env = _env()
    renderer = env.renderer
    renderer.window = _StubWindow()
    monkeypatch.setattr(type(renderer), "_to_pyglet_image", staticmethod(lambda img: object()))
    monkeypatch.setattr(type(renderer), "_draw_last_frame", lambda self: None)

    frames = []
    original = type(renderer).render_to_image

    def counting_render(self, *args, **kwargs):
        frames.append(1)
        return original(self, *args, **kwargs)

    def events_that_render(self):
        # What a paint/resize storm used to do: render from inside event dispatch.
        self.render_to_window()
        self.render_to_window()

    monkeypatch.setattr(type(renderer), "render_to_image", counting_render)
    monkeypatch.setattr(type(renderer), "_processEvents", events_that_render)

    renderer.render_to_window()
    assert len(frames) == 1
    renderer.render_to_window()
    assert len(frames) == 2  # the guard is released after each frame


def test_resize_is_applied_at_the_next_frame(monkeypatch):
    env = _env()
    renderer = env.renderer
    renderer.window = _StubWindow()
    monkeypatch.setattr(type(renderer), "_to_pyglet_image", staticmethod(lambda img: img))
    monkeypatch.setattr(type(renderer), "_draw_last_frame", lambda self: None)
    monkeypatch.setattr(type(renderer), "_processEvents", lambda self: None)

    renderer._pending_size = (320, 200)
    renderer.render_to_window()
    assert (renderer.widthPx, renderer.heightPx) == (320, 200)
    assert renderer._last_frame.size == (320, 200)
    assert renderer._pending_size is None


def test_closing_the_window_forgets_its_last_frame_and_pending_size():
    env = _env()
    renderer = env.renderer
    renderer.window = _StubWindow()
    renderer._last_frame = object()
    renderer._pending_size = (10, 10)
    env.close()
    assert not renderer.is_window_open()
    assert renderer._last_frame is None and renderer._pending_size is None


@pytest.mark.display
def test_window_events_render_one_frame_per_step(monkeypatch):
    env = _env()
    renderer = env.renderer
    frames = []
    original = type(renderer).render_to_image

    def counting_render(self, *args, **kwargs):
        frames.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(renderer), "render_to_image", counting_render)
    try:
        env.render()
        window = renderer.window
        window.dispatch_event("on_draw")
        window.dispatch_event("on_resize", 500, 300)
        window.set_size(640, 400)
        env.render()
        assert len(frames) == 2
        assert (renderer.widthPx, renderer.heightPx) == (640, 400)
    finally:
        env.close()
    assert not renderer.is_window_open()
