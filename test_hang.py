import threading
import sys
import traceback

def dump():
    print("dumping traceback")
    for thread_id, frame in sys._current_frames().items():
        print(f"Thread {thread_id}:")
        traceback.print_stack(frame)
    sys.exit(1)

t = threading.Timer(5, dump)
t.start()
print("importing nltk")
import nltk
print("success")
t.cancel()
