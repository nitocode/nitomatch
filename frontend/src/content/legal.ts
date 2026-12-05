/**
 * Legal notice of the public website (/legal), required by French law (LCEN, art. 1-1)
 * for any site published in France. Inline marks: **bold**, `code`, [text](url).
 *
 * The publisher uses the option of a private individual publishing without a business:
 * only the host's details are public, and the host holds the publisher's identity. Once
 * the project sells something (hosted analysis), this page must give the publisher's full
 * identity, and terms of sale and a privacy policy are needed.
 */
import { FEEDBACK_URL, PREVIEW, REPO_URL } from '../lib/site'
import type { Section } from './docs'

export const LEGAL_UPDATED = '2026-11-28'

/** one paragraph of the full website, another on the preview one (or none) */
const p = (full: string, preview: string) => (PREVIEW ? (preview ? [{ p: preview }] : []) : [{ p: full }])

// the preview website is served by Cloudflare, which builds it from the repository while it is private
const CLOUDFLARE = 'Cloudflare, Inc. — 101 Townsend St, San Francisco, CA 94107, USA — +1 650 319 8930 — [cloudflare.com](https://www.cloudflare.com)'
const HOST = PREVIEW ? CLOUDFLARE : 'GitHub, Inc. (GitHub Pages) — 88 Colin P. Kelly Jr. Street, San Francisco, CA 94107, USA — +1 415 735 4488 — [github.com](https://github.com)'

export const LEGAL: Record<'fr' | 'en', Section[]> = {
  fr: [
    {
      id: 'publisher',
      title: 'Éditeur',
      blocks: [
        ...p(
          "Ce site présente NitoMatch, un logiciel libre d'analyse vidéo de sports de raquette.",
          "Ce site présente, avant sa sortie, NitoMatch, un logiciel d'analyse vidéo de sports de raquette.",
        ),
        { p: "Il est édité à titre non professionnel par une personne physique. Comme le permet l'article 1-1 de la loi n° 2004-575 du 21 juin 2004 pour la confiance dans l'économie numérique (LCEN), ses nom et adresse ne sont pas publiés : ces éléments d'identification ont été communiqués à l'hébergeur." },
        ...p(
          `Contact : [ouvre une issue sur GitHub](${REPO_URL}/issues). Pour signaler une faille de sécurité, suis [la politique de sécurité](${REPO_URL}/blob/main/SECURITY.md).`,
          FEEDBACK_URL && `Contact : [donne ton avis ou signale un problème](${FEEDBACK_URL}).`,
        ),
      ],
    },
    {
      id: 'host',
      title: 'Hébergement',
      blocks: [{ p: HOST.replace('USA', 'États-Unis').replace('+1', 'téléphone : +1') }],
    },
    {
      id: 'ip',
      title: 'Propriété intellectuelle',
      blocks: [
        ...p(
          `Le code de NitoMatch, y compris celui de ce site, est un logiciel libre publié sous la [licence GNU AGPL-3.0](${REPO_URL}/blob/main/LICENSE) : tu peux le lire, le modifier et le redistribuer dans les conditions de cette licence.`,
          "Le code de NitoMatch, y compris celui de ce site, n'est pas encore publié : tous droits réservés. Il sera publié comme logiciel libre, sous la licence GNU AGPL-3.0, à la sortie.",
        ),
        ...p(
          `Le nom « NitoMatch » et son logo ne sont pas couverts par cette licence : leur usage est décrit dans la [politique de marque](${REPO_URL}/blob/main/TRADEMARKS.md).`,
          "Le nom « NitoMatch » et son logo ne peuvent pas être réutilisés sans l'accord de l'éditeur.",
        ),
        ...p(
          `NitoMatch s'appuie sur des composants tiers, dont Ultralytics YOLO11 (AGPL-3.0) pour les postures et TrackNetV3 (MIT) pour le volant : la liste complète est dans [THIRD_PARTY_NOTICES.md](${REPO_URL}/blob/main/THIRD_PARTY_NOTICES.md). Les matchs de la démo et de la page d'accueil sont simulés dans ton navigateur : ils ne montrent aucune personne réelle.`,
          "L'application s'appuiera sur des composants tiers, dont Ultralytics YOLO11 (AGPL-3.0) pour les postures et TrackNetV3 (MIT) pour le volant ; ce site n'en contient aucun. Les matchs de la démo et de la page d'accueil sont simulés dans ton navigateur : ils ne montrent aucune personne réelle.",
        ),
      ],
    },
    {
      id: 'privacy',
      title: 'Données personnelles et cookies',
      blocks: [
        {
          list: [
            "Ce site ne dépose **aucun cookie**, n'utilise **aucun outil de mesure d'audience** ni de publicité et ne charge aucune ressource d'un autre site.",
            PREVIEW
              ? "Il n'a ni compte ni formulaire : l'éditeur ne collecte **aucune donnée personnelle** sur ce site. Le lien « Donner mon avis » ouvre un service externe : seul ce que tu choisis d'y écrire est transmis à l'éditeur, selon les règles de ce service."
              : "Il n'a ni compte ni formulaire : l'éditeur ne collecte **aucune donnée personnelle**.",
            "Ton choix de langue est gardé dans le stockage local de ton navigateur pour être retenu d'une visite à l'autre. Il n'est envoyé nulle part ; tu peux l'effacer depuis les réglages de ton navigateur.",
            "La démo tourne entièrement dans ton navigateur. Une fois installée, l'application NitoMatch analyse tes vidéos sur ton ordinateur : elles ne sont envoyées ni à l'éditeur ni à un tiers.",
            PREVIEW
              ? "Pour servir les pages et protéger son service, l'hébergeur Cloudflare enregistre l'adresse IP des visiteurs : voir la [politique de confidentialité de Cloudflare](https://www.cloudflare.com/fr-fr/privacypolicy/)."
              : "Pour servir les pages et protéger son service, l'hébergeur GitHub enregistre l'adresse IP des visiteurs : voir la [déclaration de confidentialité de GitHub](https://docs.github.com/fr/site-policy/privacy-policies/github-general-privacy-statement). Il en va de même quand tu suis un lien vers github.com.",
          ],
        },
      ],
    },
  ],
  en: [
    {
      id: 'publisher',
      title: 'Publisher',
      blocks: [
        ...p(
          'This website presents NitoMatch, free and open-source video analysis software for racket sports and five-a-side football.',
          'This website presents, before its release, NitoMatch, video analysis software for racket sports and five-a-side football.',
        ),
        { p: 'It is published on a non-professional basis by a private individual. As allowed by article 1-1 of the French law no. 2004-575 of 21 June 2004 on confidence in the digital economy (LCEN), their name and address are not published: this identification has been given to the host.' },
        ...p(
          `Contact: [open an issue on GitHub](${REPO_URL}/issues). To report a security issue, follow [the security policy](${REPO_URL}/blob/main/SECURITY.md).`,
          FEEDBACK_URL && `Contact: [give feedback or report a problem](${FEEDBACK_URL}).`,
        ),
      ],
    },
    {
      id: 'host',
      title: 'Hosting',
      blocks: [{ p: HOST.replace('+1', 'phone: +1') }],
    },
    {
      id: 'ip',
      title: 'Intellectual property',
      blocks: [
        ...p(
          `The code of NitoMatch, including this website, is free software released under the [GNU AGPL-3.0 licence](${REPO_URL}/blob/main/LICENSE): you may read, change and share it under the terms of that licence.`,
          'The code of NitoMatch, including this website, is not published yet: all rights reserved. It will be released as free software, under the GNU AGPL-3.0 licence, at release.',
        ),
        ...p(
          `The name "NitoMatch" and its logo are not covered by that licence: how they may be used is described in the [trademark policy](${REPO_URL}/blob/main/TRADEMARKS.md).`,
          'The name "NitoMatch" and its logo may not be reused without the publisher’s agreement.',
        ),
        ...p(
          `NitoMatch builds on third-party components, including Ultralytics YOLO11 (AGPL-3.0) for poses and TrackNetV3 (MIT) for the shuttle: the full list is in [THIRD_PARTY_NOTICES.md](${REPO_URL}/blob/main/THIRD_PARTY_NOTICES.md). The matches in the demo and on the home page are simulated in your browser: they show no real person.`,
          'The app will build on third-party components, including Ultralytics YOLO11 (AGPL-3.0) for poses and TrackNetV3 (MIT) for the shuttle; this website contains none of them. The matches in the demo and on the home page are simulated in your browser: they show no real person.',
        ),
      ],
    },
    {
      id: 'privacy',
      title: 'Personal data and cookies',
      blocks: [
        {
          list: [
            'This website sets **no cookies**, uses **no analytics** or advertising and loads nothing from other websites.',
            PREVIEW
              ? 'It has no account and no form: the publisher collects **no personal data** on this website. The "Give feedback" link opens an external service: only what you choose to write there is passed on to the publisher, under that service’s own rules.'
              : 'It has no account and no form: the publisher collects **no personal data**.',
            'Your language choice is kept in your browser’s local storage so it is remembered between visits. It is sent nowhere; you can clear it in your browser settings.',
            'The demo runs entirely in your browser. Once installed, the NitoMatch app analyses your videos on your computer: they are sent neither to the publisher nor to anyone else.',
            PREVIEW
              ? 'To serve pages and protect its service, the host Cloudflare logs visitors’ IP addresses: see the [Cloudflare privacy policy](https://www.cloudflare.com/privacypolicy/).'
              : 'To serve pages and protect its service, the host GitHub logs visitors’ IP addresses: see the [GitHub privacy statement](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement). The same applies when you follow a link to github.com.',
          ],
        },
      ],
    },
  ],
}
