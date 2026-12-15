// Run one local benchmark at lower priority. Only the child is stopped.
#import <Foundation/Foundation.h>
#include <sys/sysctl.h>
#include <unistd.h>

static bool sample(uint64_t &swapMiB) {
    int pressure = 0;
    struct xsw_usage swap;
    size_t ps = sizeof(pressure), ss = sizeof(swap);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &ps, nullptr, 0) ||
        sysctlbyname("vm.swapusage", &swap, &ss, nullptr, 0)) {
        perror("Unable to query system pressure");
        return false;
    }
    swapMiB = swap.xsu_used >> 20;
    auto thermal = NSProcessInfo.processInfo.thermalState;
    if (pressure != 1 || thermal >= NSProcessInfoThermalStateSerious) {
        fprintf(stderr, "[guard] Memory pressure %d, thermal state %ld\n", pressure, (long)thermal);
        return false;
    }
    return true;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "Usage: %s ./build/benchmark [args...]\n", argv[0]);
            return 1;
        }
        uint64_t initial = 0, current = 0;
        if (!sample(initial)) return 2;

        NSTask *child = [NSTask new];
        child.executableURL = [NSURL fileURLWithPath:@"/usr/bin/nice"];
        NSMutableArray *args = [NSMutableArray arrayWithObjects:@"-n", @"10", @"--", nil];
        for (int i = 1; i < argc; ++i) [args addObject:[NSString stringWithUTF8String:argv[i]]];
        child.arguments = args;
        NSError *error = nil;
        if (![child launchAndReturnError:&error]) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        double start = NSProcessInfo.processInfo.systemUptime;
        uint64_t peak = initial;
        while (child.running) {
            usleep(200000);
            double elapsed = NSProcessInfo.processInfo.systemUptime - start;
            if (!sample(current) || current > initial + 256 || elapsed >= 30) {
                fprintf(stderr, "[guard] Limit reached after %.1fs, swap %llu -> %llu MiB\n",
                        elapsed, initial, current);
                if (child.running) [child terminate];
                [child waitUntilExit];
                return 2;
            }
            if (current > peak) peak = current;
        }
        fprintf(stderr, "[guard] Peak additional system swap %llu MiB\n", peak - initial);
        return child.terminationStatus;
    }
}
