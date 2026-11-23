// File: /mnt/nvme_storage/ai_projects/polystrata/include/strata/tail_skip_alert.hpp
// Purpose: Algorithmic detection of --tail-skip > 0 in the MoE router with
//          zero-daemon native GTK3 popup alert via dlopen/dlsym C ABI.

#pragma once
#include <dlfcn.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace polystrata_z420 {

inline void trigger_native_gtk3_tail_skip_warning(int tail_skip_count, int total_routed = 8) noexcept {
    static std::atomic<bool> alert_shown{false};
    if (tail_skip_count <= 0 || alert_shown.exchange(true)) return;

    const int kept_experts = (tail_skip_count < total_routed) ? tail_skip_count : (total_routed - 1);
    const int dropped_experts = total_routed - kept_experts;

    std::fprintf(stderr,
        "[PolyStrata-Accuracy-Guard] WARNING: --tail-skip %d engaged "
        "(guaranteed computing %d/%d experts; dropping up to %d cold tail experts/layer). "
        "Reasoning accuracy may degrade!\n",
        tail_skip_count, kept_experts, total_routed, dropped_experts);

    if (const char* no_gui = std::getenv("STRATA_NO_GUI_ALERT"); no_gui && no_gui[0] == '1') {
        return;
    }

    // Spawn non-blocking detached thread so inference never stalls waiting for a GUI click
    std::thread([tail_skip_count, kept_experts, total_routed, dropped_experts]() noexcept {
        void* gtk_lib = dlopen("libgtk-3.so.0", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        if (!gtk_lib) return;

        using gtk_init_check_fn = int (*)(int*, char***);
        using gtk_message_dialog_new_fn = void* (*)(void*, int, int, int, const char*, ...);
        using gtk_window_set_title_fn = void (*)(void*, const char*);
        using gtk_dialog_run_fn = int (*)(void*);
        using gtk_widget_destroy_fn = void (*)(void*);
        using g_main_context_iteration_fn = int (*)(void*, int);

        auto p_init = reinterpret_cast<gtk_init_check_fn>(dlsym(gtk_lib, "gtk_init_check"));
        auto p_msg_new = reinterpret_cast<gtk_message_dialog_new_fn>(dlsym(gtk_lib, "gtk_message_dialog_new"));
        auto p_set_title = reinterpret_cast<gtk_window_set_title_fn>(dlsym(gtk_lib, "gtk_window_set_title"));
        auto p_run = reinterpret_cast<gtk_dialog_run_fn>(dlsym(gtk_lib, "gtk_dialog_run"));
        auto p_destroy = reinterpret_cast<gtk_widget_destroy_fn>(dlsym(gtk_lib, "gtk_widget_destroy"));
        auto p_iter = reinterpret_cast<g_main_context_iteration_fn>(dlsym(gtk_lib, "g_main_context_iteration"));

        if (p_init && p_msg_new && p_run && p_destroy && p_init(nullptr, nullptr)) {
            // GTK_DIALOG_MODAL=1, GTK_MESSAGE_WARNING=1, GTK_BUTTONS_OK=1
            void* dlg = p_msg_new(nullptr, 1, 1, 1,
                "PolyStrata Accuracy Guardrail: --tail-skip %d is active!\n\n"
                "Only %d of %d routed experts per layer are guaranteed to be computed "
                "(up to %d cold DDR3 tail experts skipped per layer).\n"
                "Set \"tail_skip\": 0 (or STRATA_ROUTE_TAIL_SKIP=0) for 100%% GSM8K/ARC reasoning accuracy.",
                tail_skip_count, kept_experts, total_routed, dropped_experts);
            if (dlg) {
                if (p_set_title) p_set_title(dlg, "PolyStrata Kernel Router Warning");
                p_run(dlg);
                p_destroy(dlg);
                if (p_iter) { while (p_iter(nullptr, 0)) {} }
            }
        }
    }).detach();
}

} // namespace polystrata_z420
