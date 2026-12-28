import { useMemo, useState } from 'react';
import { Button, MenuItem, Stack } from '@mui/material';
import AddIcon from '@mui/icons-material/Add';
import Modal from '../components/ui/Modal';
import FormField from '../components/ui/FormField';
import { recordModelOf } from './localRecords';
import { useAppDefinition } from './useAppDefinition';
import { authModelOf, canCreate, loadSession } from '../auth/appAuth';

function fieldKind(column: string): 'date' | 'number' | 'select' | 'text' {
  const name = column.toLowerCase();
  if (name.includes('date')) return 'date';
  if (/(hour|amount|cost|qty|quantity)/.test(name)) return 'number';
  if (name === 'billable' || name === 'status') return 'select';
  return 'text';
}

function optionsFor(column: string): string[] {
  if (column.toLowerCase() === 'billable') return ['Yes', 'No'];
  if (column.toLowerCase() === 'status') return ['Draft', 'Submitted', 'Approved', 'Rejected'];
  return [];
}

export default function RecordsWorkspace({ pageId }: { pageId: string }) {
  const { definition, createRecord } = useAppDefinition();
  const model = recordModelOf(definition);
  const auth = authModelOf(definition);
  const session = loadSession();
  const [open, setOpen] = useState(false);
  const [values, setValues] = useState<Record<string, string>>({});
  const ownerField = auth?.ownerField || '';
  const lockOwner = Boolean(auth && session && ownerField && (
    auth.roles.find((role) => role.id === session.role)?.ownRecordsOnly
  ));
  const fields = useMemo(
    () => (model?.columns || []).filter((column) => {
      if (column === model?.idField) return false;
      // Employees cannot rename the owner field; it is filled from the signed-in user.
      if (lockOwner && column === ownerField) return false;
      return true;
    }),
    [lockOwner, model, ownerField],
  );

  if (!definition || !model || !model.createPageIds.includes(pageId)) return null;
  if (auth && !canCreate(auth, session)) return null;

  const save = () => {
    const missing = fields.find((column) => column !== model.statusField && !String(values[column] || '').trim());
    if (missing) return;
    const payload = { ...values };
    if (lockOwner && session?.name) payload[ownerField] = session.name;
    createRecord(payload);
    setValues({});
    setOpen(false);
  };

  return (
    <>
      <Stack direction="row" justifyContent="flex-end" sx={{ mb: 2 }}>
        <Button variant="contained" startIcon={<AddIcon />} onClick={() => setOpen(true)}>
          {model.createLabel || 'New record'}
        </Button>
      </Stack>
      <Modal
        open={open}
        onClose={() => setOpen(false)}
        title={model.createLabel || 'New record'}
        actions={(
          <>
            <Button onClick={() => setOpen(false)}>Cancel</Button>
            <Button variant="contained" onClick={save}>Save</Button>
          </>
        )}
      >
        <Stack spacing={2} sx={{ pt: 1 }}>
          {fields.map((column) => {
            const kind = fieldKind(column);
            const label = column.replace(/_/g, ' ');
            if (kind === 'select') {
              return (
                <FormField
                  key={column}
                  select
                  label={label}
                  value={values[column] || (column === model.statusField ? 'Submitted' : '')}
                  onChange={(event) => setValues((prev) => ({ ...prev, [column]: event.target.value }))}
                >
                  {optionsFor(column).map((option) => (
                    <MenuItem key={option} value={option}>{option}</MenuItem>
                  ))}
                </FormField>
              );
            }
            return (
              <FormField
                key={column}
                label={label}
                type={kind === 'text' ? 'text' : kind}
                InputLabelProps={kind === 'date' ? { shrink: true } : undefined}
                value={values[column] || ''}
                onChange={(event) => setValues((prev) => ({ ...prev, [column]: event.target.value }))}
              />
            );
          })}
        </Stack>
      </Modal>
    </>
  );
}
