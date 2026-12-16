/**
 * Legal notice of the public website (/legal), required by French law (LCEN, art. 1-1)
 * for any site published in France. Inline marks: **bold**, `code`, [text](url).
 *
 * The publisher uses the option of a private individual publishing without a business:
 * only the host's details are public, and the host holds the publisher's identity. Once
 * the project sells something (hosted analysis), this page must give the publisher's full
 * identity, and terms of sale and a privacy policy are needed.
 */
import { REPO_URL } from '../lib/site'
import type { Section } from './docs'

export const LEGAL_UPDATED = '2026-11-28'

const HOST =
  'GitHub, Inc. (GitHub Pages) — 88 Colin P. Kelly Jr. Street, San Francisco, CA 94107, USA — +1 415 735 4488 — [github.com](https://github.com)'

export const LEGAL: Record<'fr' | 'en', Section[]> = {
  fr: [
    {
      id: 'publisher',
      title: 'Éditeur',
      blocks: [
        { p: "Ce site présente NitoMatch, un logiciel libre d'analyse vidéo de sports de raquette et de football." },
        {
          p: "Il est édité à titre non professionnel par une personne physique. Comme le permet l'article 1-1 de la loi n° 2004-575 du 21 juin 2004 pour la confiance dans l'économie numérique (LCEN), ses nom et adresse ne sont pas publiés : ces éléments d'identification ont été communiqués à l'hébergeur.",
        },
        {
          p: `Contact : [ouvre une issue sur GitHub](${REPO_URL}/issues). Pour signaler une faille de sécurité, suis [la politique de sécurité](${REPO_URL}/blob/main/SECURITY.md).`,
        },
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
        {
          p: `Le code de NitoMatch, y compris celui de ce site, est un logiciel libre publié sous la [licence GNU AGPL-3.0](${REPO_URL}/blob/main/LICENSE) : tu peux le lire, le modifier et le redistribuer dans les conditions de cette licence.`,
        },
        {
          p: `Le nom « NitoMatch » et son logo ne sont pas couverts par cette licence : leur usage est décrit dans la [politique de marque](${REPO_URL}/blob/main/TRADEMARKS.md).`,
        },
        {
          p: `NitoMatch s'appuie sur des composants tiers, dont Ultralytics YOLO11 (AGPL-3.0) ou RF-DETR (Apache-2.0) pour les joueurs et leurs postures, et TrackNetV3 (MIT) pour le volant : la liste complète est dans [THIRD_PARTY_NOTICES.md](${REPO_URL}/blob/main/THIRD_PARTY_NOTICES.md). Les matchs de la démo et de la page d'accueil sont simulés dans ton navigateur : ils ne montrent aucune personne réelle.`,
        },
      ],
    },
    {
      id: 'privacy',
      title: 'Données personnelles et cookies',
      blocks: [
        {
          list: [
            "Ce site ne dépose **aucun cookie**, n'utilise **aucun outil de mesure d'audience** ni de publicité et ne charge aucune ressource d'un autre site.",
            "Il n'a ni compte ni formulaire : l'éditeur ne collecte **aucune donnée personnelle**.",
            "Ton choix de langue est gardé dans le stockage local de ton navigateur pour être retenu d'une visite à l'autre. Il n'est envoyé nulle part ; tu peux l'effacer depuis les réglages de ton navigateur.",
            "La démo tourne entièrement dans ton navigateur. Une fois installée, l'application NitoMatch analyse tes vidéos sur ton ordinateur : elles ne sont envoyées ni à l'éditeur ni à un tiers.",
            "Pour servir les pages et protéger son service, l'hébergeur GitHub enregistre l'adresse IP des visiteurs : voir la [déclaration de confidentialité de GitHub](https://docs.github.com/fr/site-policy/privacy-policies/github-general-privacy-statement). Il en va de même quand tu suis un lien vers github.com.",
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
        {
          p: 'This website presents NitoMatch, free and open-source video analysis software for racket sports and football.',
        },
        {
          p: 'It is published on a non-professional basis by a private individual. As allowed by article 1-1 of the French law no. 2004-575 of 21 June 2004 on confidence in the digital economy (LCEN), their name and address are not published: this identification has been given to the host.',
        },
        {
          p: `Contact: [open an issue on GitHub](${REPO_URL}/issues). To report a security issue, follow [the security policy](${REPO_URL}/blob/main/SECURITY.md).`,
        },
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
        {
          p: `The code of NitoMatch, including this website, is free software released under the [GNU AGPL-3.0 licence](${REPO_URL}/blob/main/LICENSE): you may read, change and share it under the terms of that licence.`,
        },
        {
          p: `The name "NitoMatch" and its logo are not covered by that licence: how they may be used is described in the [trademark policy](${REPO_URL}/blob/main/TRADEMARKS.md).`,
        },
        {
          p: `NitoMatch builds on third-party components, including Ultralytics YOLO11 (AGPL-3.0) or RF-DETR (Apache-2.0) for the players and their poses, and TrackNetV3 (MIT) for the shuttle: the full list is in [THIRD_PARTY_NOTICES.md](${REPO_URL}/blob/main/THIRD_PARTY_NOTICES.md). The matches in the demo and on the home page are simulated in your browser: they show no real person.`,
        },
      ],
    },
    {
      id: 'privacy',
      title: 'Personal data and cookies',
      blocks: [
        {
          list: [
            'This website sets **no cookies**, uses **no analytics** or advertising and loads nothing from other websites.',
            'It has no account and no form: the publisher collects **no personal data**.',
            'Your language choice is kept in your browser’s local storage so it is remembered between visits. It is sent nowhere; you can clear it in your browser settings.',
            'The demo runs entirely in your browser. Once installed, the NitoMatch app analyses your videos on your computer: they are sent neither to the publisher nor to anyone else.',
            'To serve pages and protect its service, the host GitHub logs visitors’ IP addresses: see the [GitHub privacy statement](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement). The same applies when you follow a link to github.com.',
          ],
        },
      ],
    },
  ],
}
