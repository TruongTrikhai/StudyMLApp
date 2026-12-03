/// <reference types="vite/client" />
declare module '*.mdx' {
  const Lesson: import('react').ComponentType<import('./registry').LessonProps>
  export default Lesson
}
