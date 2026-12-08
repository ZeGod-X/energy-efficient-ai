# Measuring RAM and energy

`src/measure_resources.py` measures each model in a separate fresh process. It
uses a deterministic synthetic input at that model's deployed input size, so
this resource check does not require CIFAR-10 data and does not measure model
accuracy. It reports process peak working set and private-memory increase
above the imported PyTorch runtime baseline. Peak working set includes Python,
PyTorch, and inference allocations; it is not the model weights' size alone.

Run the default RAM and supported-counter check from the project root:

```powershell
.\.venv\Scripts\python.exe .\src\measure_resources.py --inference-runs 1000
```

The report is written to `vercel-site/results/resource_measurement.json` and is
read by the website. It records the machine, thread count, input size, method,
and measurement date so the RAM figures have context. Re-run it on the target
edge device to replace the workstation measurements. The tool never downloads
datasets or installs packages.

## Energy counters

On Linux, the script reads Intel CPU package RAPL counters when readable under
`/sys/class/powercap`. It labels this as **CPU package energy** because it does
not include the complete device, screen, or other system power. If the counters
are not exposed or readable, the report says “not measured.” The current
Windows run did not expose a counter through this supported path.

For whole-device energy, use a plug-in power meter that records Wh. Measure an
idle baseline for a time interval similar to the model run. Then run only one
model for many inferences, record the active Wh over the inference window, and
subtract the idle energy for the same duration. Use the net Wh and the actual
inference count with the matching model:

```powershell
.\.venv\Scripts\python.exe .\src\measure_resources.py `
  --model student_mobilenetv2_ce --inference-runs 10000 `
  --meter-net-energy-wh 0.012 --meter-inference-count 10000
```

Replace `0.012` with the meter's measured **net** energy after idle subtraction;
the example is only a command-format example and is not a project result. Run
the same procedure separately for `teacher_resnet18`. When `--model` is used,
the script merges that model's new reading into the existing report so the
second run preserves the first model's result. The report labels manual data as
whole-device wall energy and calculates mJ per inference from the supplied
meter reading. Do not infer energy from latency, model size, CPU utilization,
or a battery percentage.

## Current workstation reading

The report bundled with the app contains an isolated-process Windows CPU
measurement made with 14 PyTorch threads and 100 synthetic-input inferences.
The measured peak working set includes the runtime as described above. Energy
remains not measured because no supported counter or external meter reading was
available during that run. These readings describe this workstation and are
not phone or edge-device measurements.

