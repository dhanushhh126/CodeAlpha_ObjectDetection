
from deep_sort_realtime.deepsort_tracker import DeepSort


# Initialize Deep SORT tracker
def create_tracker():

    tracker = DeepSort(
        max_age=30,
        n_init=1,
        nms_max_overlap=1.0
    )

    return tracker
