import { expect, it } from 'vitest'
import { uploadDataset } from '@/api/datasets'

it('rejects an upload cancelled before its mutation starts', async () => {
  const controller = new AbortController()
  controller.abort()
  const file = new File(['hello'], 'sample.txt')
  await expect(uploadDataset(file, { signal: controller.signal })).rejects.toMatchObject({
    type: 'aborted',
  })
})
