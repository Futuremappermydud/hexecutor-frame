#pragma once
// Persistent worker threads for the per-frame crop / detector-prep fan-out. Replaces std::async(std::launch::async),
// which starts and joins a new OS thread for every task (3+ per frame with two hands).
//
// TaskPool::wait(future) runs queued tasks on the waiting thread until the queue is empty, and only then blocks.
// That makes nested fan-out (a task that submits and waits on its own sub-task) deadlock-free for any pool size:
// a thread blocks only once its dependency has been taken off the queue by a running thread.
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace nirhands {

class TaskPool {
public:
    explicit TaskPool(int threads) {
        for (int i = 0; i < threads; ++i) workers_.emplace_back([this] { loop(); });
    }
    ~TaskPool() {
        {
            std::lock_guard<std::mutex> l(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    TaskPool(const TaskPool&) = delete;
    TaskPool& operator=(const TaskPool&) = delete;

    // Process-wide pool; NIRHANDS_POOL_THREADS sets its size (default 3).
    static TaskPool& shared() {
        static TaskPool pool([] {
            const char* e = std::getenv("NIRHANDS_POOL_THREADS");
            const int n = e ? std::atoi(e) : 3;
            return n > 0 ? n : 1;
        }());
        return pool;
    }

    template <class F>
    auto submit(F&& f) -> std::future<std::invoke_result_t<std::decay_t<F>>> {
        using R = std::invoke_result_t<std::decay_t<F>>;
        auto task = std::make_shared<std::packaged_task<R()>>(std::forward<F>(f));
        auto fut = task->get_future();
        {
            std::lock_guard<std::mutex> l(m_);
            q_.emplace_back([task] { (*task)(); });
        }
        cv_.notify_one();
        return fut;
    }

    template <class R>
    R wait(std::future<R>& f) {
        while (f.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            std::function<void()> job;
            {
                std::lock_guard<std::mutex> l(m_);
                if (q_.empty()) break;
                job = std::move(q_.front());
                q_.pop_front();
            }
            job();
        }
        return f.get();
    }

private:
    void loop() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [this] { return stop_ || !q_.empty(); });
                if (stop_ && q_.empty()) return;
                job = std::move(q_.front());
                q_.pop_front();
            }
            job();
        }
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> q_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
};

}  // namespace nirhands
