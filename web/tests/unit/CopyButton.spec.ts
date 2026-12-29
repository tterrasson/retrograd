import { expect, it, vi } from 'vitest'
import CopyButton from '@/features/shared/CopyButton.vue'
import { mountWithPlugins } from './mount'

it('reads the latest journal text only on click', async () => {
  const writeText = vi.fn().mockResolvedValue(undefined)
  const text = vi.fn(() => 'latest')
  const wrapper = mountWithPlugins(CopyButton, { props: { text } })
  try {
    vi.stubGlobal('navigator', { clipboard: { writeText } })
    expect(text).not.toHaveBeenCalled()
    await wrapper.get('button').trigger('click')
    expect(text).toHaveBeenCalledTimes(1)
    expect(writeText).toHaveBeenCalledWith('latest')
  } finally {
    vi.unstubAllGlobals()
    wrapper.unmount()
  }
})
