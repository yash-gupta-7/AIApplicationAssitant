"use client";

/**
 * Same localStorage-JWT constraint as the dashboard page: a server
 * component can't read the token during SSR, so this redirects client-side
 * on mount instead of rendering server-side.
 */

import { useEffect } from "react";
import { useRouter } from "next/navigation";
import { getToken } from "@/lib/api";

export default function Home() {
  const router = useRouter();

  useEffect(() => {
    router.replace(getToken() ? "/dashboard" : "/login");
  }, [router]);

  return (
    <main className="flex min-h-screen flex-col items-center justify-center p-24">
      <h1 className="text-4xl font-bold">AI Resume Tailoring Agent</h1>
      <p className="mt-4 text-lg text-gray-600">Loading...</p>
    </main>
  );
}
