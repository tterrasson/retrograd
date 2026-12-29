<script setup lang="ts">
import { onScopeDispose, ref } from 'vue'
import { mdiCheck, mdiContentCopy } from '@mdi/js'

const props = withDefaults(
  defineProps<{ text: string | (() => string); label?: string; size?: string }>(),
  {
    label: 'Copy',
    size: 'small',
  },
)
const done = ref(false)
let disposed = false
let timer: ReturnType<typeof setTimeout> | undefined

async function copy() {
  try {
    // A getter is read at click time: a long text is not rebuilt on every render.
    const value = typeof props.text === 'function' ? props.text() : props.text
    await navigator.clipboard.writeText(value)
    if (disposed) return
    done.value = true
    if (timer) clearTimeout(timer)
    timer = setTimeout(() => (done.value = false), 1500)
  } catch {
    done.value = false
  }
}
onScopeDispose(() => {
  disposed = true
  if (timer) clearTimeout(timer)
})
</script>

<template>
  <v-btn
    :icon="done ? mdiCheck : mdiContentCopy"
    :size="size"
    variant="text"
    :aria-label="label"
    :title="label"
    @click.stop="copy"
  />
</template>
