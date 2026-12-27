"""Read-only checks. Run from the project root with its Python environment."""
from pathlib import Path
import ast, csv, sys, json, re, math, subprocess, importlib.metadata as md
root=Path.cwd()
issues=[]
def check(ok,msg):
    if not ok: issues.append(msg)
def git(*args):
    return subprocess.check_output(['git',*args],text=True,encoding='utf-8',errors='replace')
def scan(p):
    s=p.read_text(encoding='utf-8-sig')
    pat=r'(?i)(?:[\w.+-]+@[\w.-]+\.\w{2,}|\bw\d{8}\b|[a-z]:[\\/]users[\\/]|(?:ghp_|github_pat_|AKIA)[A-Za-z0-9_]{14,}|-{5}BEGIN .*PRIVATE KEY|(?:password|api_key|access_token|secret)\s*[:=]\s*["\x27][^"\x27]{6,})'
    if re.search(pat,s):issues.append('Review possible private content in '+str(p))
    return s
def main():
    check(Path(git('rev-parse','--show-toplevel').strip()).resolve()==root,'Use the repository root')
    deps={l.split('==')[0].lower():l.split('==')[1] for l in scan(Path('requirements.txt')).splitlines() if '==' in l and not l.startswith('#')}
    imports=set()
    folder=Path('evidence/university')
    def rows(fn):
        with (folder/fn).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    cms=rows('09_confusion_matrix_counts.csv')
    scores=rows('09_university_test_metrics.csv')
    check(len(cms)==len(scores)==4,'Check model counts')
    for c,m in zip(cms,scores):
        tn,fp,fn,tp=[int(c[k]) for k in ('True Negative','False Positive','False Negative','True Positive')]
        check((tn+fp,fn+tp)==(42616,72) and c['Model']==m['Model'] and float(c['Cutoff'])==float(m['Cutoff']),'Check test support or cutoff')
        for k,v in [('Precision',tp/(tp+fp)),('Recall',tp/(tp+fn)),('F1',2*tp/(2*tp+fp+fn))]:
            check(math.isclose(v,float(m[k]),rel_tol=1e-12),'Metric mismatch: '+k)
    splits=rows('05_split_summary.csv')
    check(sum(int(r['Total Transactions']) for r in splits)==284807 and sum(int(r['Fraudulent Transactions']) for r in splits)==492,'Check split reconciliation')
    candidates=[]
    for base,n in [('scripts',28),('University_Preliminary_Analysis/scripts',9)]:
        paths=sorted(Path(base).rglob('*.py'))
        for i in range(1,n+1):
            check(sum(p.name.startswith(f'{i:02}_') for p in paths)==1,f'{base}: check step {i}')
        for p in paths:
            s=scan(p)
            if not s.strip():continue
            candidates.append(p)
            if base!='scripts' and re.search(r'\d{8}_\d{6}',s):issues.append('Inspect timestamp in '+str(p))
            try:
                tree=ast.parse(s);compile(tree,str(p),'exec')
            except SyntaxError as exc:
                issues.append(f'Syntax: {p} line {exc.lineno}');continue
            for x in ast.walk(tree):
                if isinstance(x,ast.Import): imports.update(a.name.split('.')[0] for a in x.names)
                if isinstance(x,ast.ImportFrom) and x.module:imports.add(x.module.split('.')[0])
    check(Path('University_Preliminary_Analysis/scripts/pipeline_paths.py').is_file(),'Check path helper location')
    aliases={'sklearn':'scikit-learn','PIL':'pillow','imblearn':'imbalanced-learn','mpl_toolkits':'matplotlib'}
    for key in (imports-sys.stdlib_module_names-{p.stem for p in candidates})|{'openpyxl'}:
        check(aliases.get(key,key.lower()) in deps,'Check dependency: '+key)
    for name,v in deps.items():
        try:check(md.version(name)==v,'Version differs: '+name)
        except md.PackageNotFoundError:issues.append('Missing: '+name)
    check(subprocess.run([sys.executable,'-m','pip','check'],capture_output=True).returncode==0,'Run pip check locally')
    for p in [Path('README.md'),Path('.gitignore'),Path('requirements.txt'),Path('tools/verify_release.py'),*Path('docs').glob('reproduction.md'),*Path('evidence').rglob('*.csv'),*Path('notebooks').glob('LD7187*.ipynb')]:
        if p.is_symlink() or not p.resolve().is_relative_to(root):issues.append('External path excluded');continue
        if p.stat().st_size>=5*1024**2:issues.append('Review size: '+str(p));continue
        s=scan(p)
        if p.suffix=='.ipynb':
            for c in json.loads(s)['cells']:
                if c['cell_type']=='code':
                    check(not c.get('outputs'),'Notebook contains outputs')
                    compile(''.join(c['source']),str(p),'exec')
        if p.suffix=='.md':
            for link in re.findall(r'\]\(([^ )]+)\)',s):
                if '://' not in link and not link.startswith('#'):check((p.parent/link.split('#')[0]).exists(),'Check links in '+str(p))
        candidates.append(p)
    for p in candidates:
        check(subprocess.run(['git','check-ignore','-q','--no-index','--',str(p)]).returncode==1,'Check ignore rule: '+str(p))
    paths=git('ls-files','--others','--exclude-standard','-z').strip('\x00').split('\x00')
    others=set(filter(None,paths))-{p.as_posix() for p in candidates}
    check(not others,f'{len(others)} additional untracked files withheld. Review git status locally.')
    check(not git('ls-files','-ci','--exclude-standard'),'Tracked files match exclusions')
    check(not git('diff','--cached','--name-only'),'Existing staged changes need review')
    check(subprocess.run(['git','diff','--check'],capture_output=True).returncode==0,'Whitespace issues')
    print('Candidate paths for review only:')
    print('\n'.join(sorted(set(p.as_posix() for p in candidates))))
    print('Review flags:',len(issues))
    for issue in issues: print(issue)
    return int(bool(issues))
if __name__=='__main__':sys.exit(main())
