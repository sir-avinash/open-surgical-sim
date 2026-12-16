"""Revision identity checks shared by numerical learning entry points."""

def validate_demo_revision(metadata,task,source,*,explicit=False):
    if metadata.get('task')!=task:raise ValueError('Demonstration task does not match')
    recorded=metadata.get('task_source')
    if recorded is not None and recorded!=source:
        raise ValueError('Demonstration source revision does not match')
    if explicit and recorded is None:
        raise ValueError('Explicit source selection requires demonstration task_source metadata')


    # Older archives did not record source evidence. Check supplied evidence
    # against the catalog, never by opening a path supplied by the archive.
    evidence=metadata.get('source_entry')
    if evidence is not None:
        if not isinstance(evidence,dict):
            raise ValueError('Demonstration source_entry must be an object')
        from surgical_sim.tasks.catalog import catalog
        row=next((row for row in catalog() if row['id']==task and row['source']==source),None)
        if row is None:
            raise ValueError('Demonstration source entry has no matching registered task')
        expected=row['source_entry']
        for field in ('path','sha256','status'):
            if field in evidence and evidence[field]!=expected.get(field):
                raise ValueError(f'Demonstration source entry {field} does not match pinned source')
