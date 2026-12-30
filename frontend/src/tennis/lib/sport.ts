import { useRoute } from 'vue-router'

/** Whether these screens show padel: the route says it (router.ts, `meta.sport`). */
export const usePadel = () => useRoute().meta.sport === 'padel'
