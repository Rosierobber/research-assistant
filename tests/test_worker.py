import time

from research_assistant.worker import Worker


def wait(w):
    end = time.time() + 5
    while w.state.running and time.time() < end:
        time.sleep(0.01)


def test_one_task_at_a_time_and_problems_are_shown():
    w = Worker()

    def slow(say, stop):
        while not stop():
            say(1, 2, "x")
            time.sleep(0.01)
        return "stopped well"

    assert w.start("a", slow) and not w.start("b", slow)
    w.stop()
    wait(w)
    assert w.state.message == "stopped well"
    assert w.start("c", lambda say, stop: 1 / 0)
    wait(w)
    assert "ZeroDivisionError" in w.state.problem
