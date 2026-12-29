"""Public-test-only runtime diagnostics; executed inside the PA sandbox."""
import ast,sys

def traced_pa(pa,code,tests,target):
    events=[];last={};return_lines=set();unsupported=False
    counts=dict(total=0,explicit=0,exceptional=0)
    try:
        tree=ast.parse(code)
        func=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==target)
        def walk(n):
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda)):return
            if isinstance(n,ast.Return):return_lines.update(range(n.lineno,getattr(n,'end_lineno',n.lineno)+1))
            if isinstance(n,(ast.Yield,ast.YieldFrom,ast.Await)):
                nonlocal unsupported
                unsupported=True
            for c in ast.iter_child_nodes(n):walk(c)
        for n in func.body:walk(n)
    except (SyntaxError,StopIteration,TypeError,ValueError):unsupported=True
    def trace(frame,event,arg):
        if frame.f_code.co_name==target and frame.f_code.co_filename=='<string>':
            key=id(frame)
            if event=='call':last[key]='call'
            elif event=='exception':last[key]='exception'
            elif event=='line':last[key]='line'
            elif event=='return':
                exceptional=last.get(key)=='exception'
                explicit=frame.f_lineno in return_lines and not exceptional
                counts['total']+=1;counts['explicit']+=int(explicit);counts['exceptional']+=int(exceptional)
                value=repr(arg)[:256] if type(arg) in (str,int,float,bool,type(None)) else '<'+type(arg).__name__+'>'
                if len(events)<100:events.append(dict(line=frame.f_lineno,explicit=explicit,exceptional=exceptional,value=value))
                last.pop(key,None)
        return trace
    previous=sys.gettrace()
    try:
        sys.settrace(trace)
        result=pa(code,tests)
    finally:sys.settrace(previous)
    result['readiness']=dict(target=target,returns=events,return_counts=counts,unsupported=unsupported,
        ready=counts['total']>0 and not unsupported and counts['explicit']==counts['total'] and counts['exceptional']==0,
        definition='Every observed target-function return during public tests is an explicit return; no exception-unwind or implicit fallthrough. Not a correctness judgment.')
    return result
