# FRReact Desktop User Guide

## Continuous T/P databases

The desktop installer builds **PyGCC_SPEQ23** locally. Select it in the component search to check individual aqueous, gas or solid standards and water. Enter 225–340 °C and 17.70–18.68 MPa absolute. Blank entries are unavailable at the selected state. Keep the equation, source and status with any exported log K. Gas standard states require a separate fugacity model for working pressures. Additional registered databases and histories below require separate data and solver installations.

Open **Database Manager → PhreeqcRM → Continuous T/P databases…**. New compatible 23-mineral HT histories default to **SUPCRTBL_HT** in liquid water at 225–340 °C and 17–20 MPa absolute. Ti(IV) hydrolysis constants above 300 °C rely on a conditional extrapolation.

- **Calculate aqueous state** combines G, W and N by recipe water mass. Fractions must sum to one. The program speciates fresh feeds at the specified temperature and pressure without mineral transfer. A dash marks an unavailable saturation index.
- **Prepare history…** accepts an original frozen 23-phase GEMS3K input. Review the stage conditions separately, then save the new input. The A0 conditions stay fixed. Submission is separate. Existing jobs and checkpoints retain their databases.
- **phreeqc_HT, llnl_HT, Thermoddem_HT and pitzer_HT** cover 225–340 °C and 17.70–18.68 MPa for aqueous and compatible calcite exchange calculations. Use **Export temperature band…** again whenever the pressure changes or the temperature leaves the indicated band.

Transport sets the proportions of incoming and resident water in a history. The solver uses prescribed stage temperatures and pressures. It does not solve the heat balance of mixing. The original tables require a separate registered installation.

### Check mineral precipitation rules

New 23-phase PhreeqcRM HT histories record the version `rm-wet-precipitation/1` and the treatment of each mineral under `plan.model.precipitation.modes` in the input file. A0 speciates the water and preserves all initial solids. At positive time, pyrite and 14 other phases may precipitate at local equilibrium on permitted wet surfaces with available pore space. The water and the minerals accessible for dissolution in that step supply the elements. The pyrite oxidation law governs dissolution only.

This scenario allows a mineral to form from zero initial stock. Its growth depends on saturation after coupled reactions and on shared pore space. Nucleation times have not been calibrated. Existing histories retain their original rules on restart. To study the new mechanism, prepare a new history from the original input and start at A0.

## High-temperature tables

Open **Database Manager → PhreeqcRM → High-temperature tables…**. Choose the source, temperature and absolute pressure to verify the file and copy its path. This leaves all jobs unchanged. The 11 frozen FRReact HT tables require the HT adapter and retain 23 phases. Ti(IV) above 300 °C relies on a conditional extrapolation.

LLNL, Thermoddem V1.10, phreeqc.dat and Pitzer each have 25 PyGCC research tables. Use each file only at the stated temperature and pressure. Check unmatched phases before use. No subset qualifies for a full production history. The Pitzer interactions lack a new high-temperature brine fit.

## Compare fields in 3D

Select one run in Results Explorer and click **3D Comparison** for two times from the same run. You can also Ctrl-select two fields in the run details and click **Compare fields in 3D…**. For different runs, select two rows in Results Explorer. Choose the run, stage or snapshot and variable separately on each side. Use **Refresh fields** to list new snapshots. Linking the cameras keeps variables and colour scales independent.

## Monitoring adaptive fluid renewal

For PhreeqcRM HT jobs with this policy, run `bin/frreact native rm-ht status --steps`. Times are in seconds. The `configured` flag shows which jobs use the policy. The `loaded` field identifies the version reported by the latest worker. Use `last_accepted.duration_s` for the actual step length. The fields `next_s` and `trial_s` give a proposed duration and the trial end time, respectively. Feed changes, film closure and scheduled outputs may require shorter steps. Growth resumes when chemistry and flow stabilize.

On the compute host, `bin/frreact native rm-ht monitor` checks the queue, checkpoints and disk space and updates `var/run/rm-ht-monitor/status.md`. Add `--hourly` to repeat until the monitored jobs finish. Only one hourly monitor is needed.

## CT field snapshots

In an adaptive PhreeqcRM HT history, open the registered run in **Experiment Designer → Schedule snapshots…** or **Compute Manager → Snapshots…**. You can edit queued, paused and running jobs. During a run, choose times at or after the current trial end. If a commit is underway, save again when the next trial starts. Clear the box and save to cancel future outputs. A process started before this upgrade must reload from a checkpoint once. Enter cumulative times such as `10d, 90d, 0.5yr`. Days are the default. One year is 365.25 days. A0 and stage ends are automatic. The solver may shorten steps to reach the requested times, which can affect the numerical trajectory. For observation without changing step boundaries, use **Save current field** in Compute Manager while the run is active.

The current field is the latest committed state. The same state is stored only once. In **Results Explorer**, open a run and its fields to view the grid, export CSV, or select **Delete field…**. Deletion removes the derived grid and variables. It preserves the run, source inputs, balances and restart files. An intermediate field may be impossible to reproduce after restart files rotate. Remove saved view and analysis references before deletion. Face fluxes are available at stage endpoints.

## Getting started

Start FRReact with `bin/frreact`. English is the default on first launch. Choose **Help → Language / 界面语言 → 简体中文** to switch to Chinese. Choose **帮助 → 界面语言 / Language → English** to switch back. The desktop remembers your choice. F1 opens this guide. Shift+F1 opens help for the current page.

Use **File → New demo project** to try the workflow with synthetic data. For research, create a project, import a CT structure bundle from the Project menu and verify the voxel size, orientation, grid and material classes. Use Project Explorer to navigate samples, models, experiments, runs and databases. F11 expands the workspace.

Use a system input method to type Chinese. If none is available, click in a text field and press **Ctrl+Shift+P** to toggle the built-in Pinyin input. Type lowercase Pinyin and press Space or a number to select a candidate. Use [ and ] to turn pages, Enter to insert the letters or Escape to discard the composition. Numeric fields and deletion confirmations use direct input.

## Model and chemistry

In **Model Editor**, choose the project and a revision. Check the CT regions, initial water, mineral inventories, allowed phases, porosity, boundary conditions, stage duration, flow direction and units. Select the chemistry engine and transport backend. Check that the database and native files match the selected system. Review the inlet recipe, temperature and absolute pressure at each stage.

Validate the model, resolve any missing mappings or units and save a revision. A saved revision identifies the model used by a run. Create a new revision to change an existing experiment. Use Database Manager to inspect the available thermodynamic databases.

## Experiment design

Choose a base model in **Experiment Designer**. Set the task name, MPI ranks and component groups. Check stage order, time units, fluid recipes and flow rates. Build and check the plan, inspect the preview and address any validation failures. Save the inputs or queue the run. A queued request can still be waiting for resources or preparation.

## Compute Manager

The **Order** column shows each engine's waiting list. **▶** marks the running job, **1** is next and **—** means outside the queue. Select one waiting PhreeqcRM HT or GEMS3K CT task and click **Move Up** or **Move Down**, or right-click the task. Each move saves immediately, leaving the active computation in place. Sorting a column changes only the view. **Created** shows local registration time in both Compute and Results.

A completion dependency holds the waiting tasks if the first job fails or pauses. Resume that job to continue. On the compute host, `bin/frreact native rm-ht status --steps` reports `queue_position` and `after_success`.

Select a run in **Compute Manager** to see its job identifier, inputs and status. A trial step may be rejected. Use accepted time to measure committed progress. A0 is the initial equilibrium state. For a stage comparison, verify both endpoints and their checkpoint identities.

Use **Pause** to request a safe stop. Wait for **Paused** and for the worker to release its locks. Use **Resume** to continue a paused run. **Cancel task…** ends scheduling and keeps existing results, logs and checkpoints. A cancelled run cannot be resumed from the desktop.

**Delete results…** also works directly on paused local runs. It cancels the selected paused tasks and removes their owned results. Check each run ID, directory, file count and size. Type the exact lowercase word `delete` and confirm. Deletion is permanent. It includes fields, endpoints, checkpoints, logs, failure records, job folders and dedicated caches. The original sample, model, experiment design and other runs are retained. Active jobs, shared evidence and files of uncertain ownership are protected.

## Results and 3D views

Open **Results Explorer** and filter by project, status, sample or time. Select a run to inspect its fields. Check units and the selected stage before exporting. Missing data and zero inventory have different meanings. For a 3D comparison, select one or two runs. Check grid alignment, units and colour ranges on both sides. Existing project names, notes and raw solver output stay in their original language.

## Analysis and export

Open **Analysis Studio** from a run or the Analysis menu. Select the field, spatial region and reference stage. Review the displayed units, missing values and normalization. Save a template for repeatable analysis. Export the current results or report and record the run ID, model revision and checkpoint alongside the export.
