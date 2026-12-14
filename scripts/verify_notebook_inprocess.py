"""Execute pure-Python notebook cells without opening a Jupyter/ZMQ socket."""
import os,json,traceback
from pathlib import Path
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from traitlets.config import Config
ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    os.chdir(ROOT);nb=nbformat.read(ROOT/'CGA_2018_Experiment_V6.ipynb',as_version=4)
    cfg=Config();cfg.HistoryManager.hist_file=':memory:';shell=InteractiveShell.instance(config=cfg);count=0
    for idx,cell in enumerate(nb.cells):
        if cell.cell_type!='code':continue
        count+=1
        with capture_output(stdout=True,stderr=True,display=True) as output:
            result=shell.run_cell(cell.source,store_history=False)
        error=result.error_before_exec or result.error_in_exec
        if error:raise RuntimeError(f'Notebook code cell {idx} failed: {error}') from error
        cell.execution_count=count;cell.outputs=[]
        if output.stdout:cell.outputs.append(nbformat.v4.new_output('stream',name='stdout',text=output.stdout))
        if output.stderr:cell.outputs.append(nbformat.v4.new_output('stream',name='stderr',text=output.stderr))
        for rich in output.outputs:cell.outputs.append(nbformat.v4.new_output('display_data',data=rich.data,metadata=rich.metadata or {}))
        print('executed code cell',idx,flush=True)
    for name in ['RUN_LR','RUN_NEURAL','FREEZE_FOR_FINAL','MATERIALIZE_HOLDOUT','ENABLE_FINAL_TEST','RUN_PAPER2018_GROUPED5','RUN_PAPER2018_LOPO','RUN_V7']:assert shell.user_ns[name] is False
    assert str(shell.user_ns['final_result']).startswith('SKIPPED')
    assert not (ROOT/'private').exists() and not (ROOT/'outputs/final_frozen').exists()
    nb.metadata['execution_verification']={'method':'IPython in-process','reason':'Jupyter TCP/IPC socket binding forbidden by execution environment','real_Jupyter_kernel':False,'Colab_executed':False,'actual_holdout_read':False}
    nbformat.validate(nb);nbformat.write(nb,ROOT/'outputs/verification/executed_notebook_inprocess.ipynb')
    report={'code_cells_executed':count,'errors':0,'method':'IPython in-process, no kernel server','Jupyter_kernel_execution':False,'Colab_execution':False,'all_training_and_test_flags_false':True,'actual_holdout_read_or_evaluated':False}
    (ROOT/'outputs/verification/notebook_execution.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
