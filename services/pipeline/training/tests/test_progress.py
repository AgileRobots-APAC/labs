from training.application.progress import latest_progress, progress_events


def test_progress_events_skip_malformed_and_unknown_lines() -> None:
    events = progress_events(
        [
            'trainer says {"step": nope}',
            '{"event":"step","step":7,"total":100,"loss":0.25,"lr":0.0001}',
            '{"event":"checkpoint","step":7,"path":"checkpoints/7"}',
            '{"event":"step","step":"bad"}',
            '{"event":"done","status":"ok"}',
        ]
    )

    assert [(event.event, event.step) for event in events] == [("step", 7), ("checkpoint", 7)]


def test_latest_progress_reports_the_last_step_with_its_total_and_metrics() -> None:
    progress = latest_progress(
        progress_events(
            [
                '{"event":"step","step":3,"total":100,"loss":0.5}',
                '{"event":"step","step":7,"total":100,"loss":0.25,"lr":0.0001}',
                '{"event":"checkpoint","step":7,"path":"checkpoints/7"}',
            ]
        )
    )

    assert progress is not None
    assert progress.current == 7
    assert progress.total == 100
    assert progress.message == "loss=0.25 lr=0.0001"
    assert (progress.loss, progress.eval_loss) == (0.25, None)


def test_latest_progress_carries_the_latest_eval_loss_as_a_field() -> None:
    progress = latest_progress(
        progress_events(
            [
                '{"event":"eval","step":200,"loss":0.61}',
                '{"event":"eval","step":400,"loss":0.52}',
                '{"event":"step","step":450,"total":1000,"loss":0.4}',
            ]
        )
    )

    assert progress is not None
    assert (progress.loss, progress.eval_loss) == (0.4, 0.52)


def test_latest_progress_is_none_without_a_step_event() -> None:
    assert latest_progress(progress_events(['{"event":"eval","step":200,"loss":0.61}'])) is None


def test_progress_message_carries_the_latest_train_and_eval_loss() -> None:
    progress = latest_progress(
        progress_events(
            [
                '{"event":"step","step":200,"loss":0.5,"lr":0.0001}',
                '{"event":"eval","step":200,"loss":0.61}',
                '{"event":"step","step":400,"loss":0.25,"lr":0.0001}',
            ]
        )
    )

    assert progress is not None
    assert progress.current == 400
    assert progress.message == "loss=0.25 lr=0.0001 eval_loss=0.61"
